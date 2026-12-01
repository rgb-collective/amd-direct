//! The images of a captured dispatch (docs/dispatch-capture.md, "Images and samplers"): what a
//! T# says, where the replay puts an image's texels, how the copies of a T# the program reads
//! are pointed at a shadow copy, and how a written image is compared with the emulator's.
//!
//! Routes. Texels delivered in guest layout in a tile mode every GFX10 part addresses alike
//! (LINEAR, 256B_S, 4KB_S, 64KB_S) and without COMPRESSION_EN are ordinary guest bytes: they are
//! mapped at the T#'s base address and the T# stays as it is. Everything else gets a shadow
//! copy: guest bytes in a mode laid out for the PS5's 16 pipes (64KB_R_X, 64KB_Z_X, 64KB_S_T),
//! bytes the hook delivered `linear`, and images with COMPRESSION_EN (delivered expanded, with
//! no metadata surface). The shadow copy is LINEAR unless another mode is asked for:
//!
//! - the iGPU loads, samples and stores LINEAR textures of every shape and format the probe
//!   ran (src/tex_probe.rs) bit for bit, as it does the three S modes;
//! - it is the layout of a `linear` delivery, so those bytes are mapped as they are;
//! - its base only needs 256-byte alignment and no address bit depends on the pipe count;
//! - a 1D texture has no other layout.
//!
//! A standard swizzle (64KB_S) would serve as well and is selectable for cross-checking; the
//! only thing it would add is cache locality, which a replay does not need.
//!
//! One texture can be named by several T#s (a level read and the next level written, say).
//! They share its place in the replay; each keeps its own view of it, and a written image is
//! compared and shown through the T# the program stores with.

use crate::replay::{Capture, GUEST_SIZE, GUEST_START, Range};
use amd_direct::tile::{self, Format, Kind, Layout, Level, Surface};
use std::collections::BTreeMap;

/// Guest memory by 4 KiB page.
pub type Pages = BTreeMap<u64, Vec<u8>>;
const PAGE: u64 = 4096;

fn read_bytes(pages: &Pages, addr: u64, out: &mut [u8]) -> bool {
    for (i, b) in out.iter_mut().enumerate() {
        let a = addr + i as u64;
        match pages.get(&(a & !(PAGE - 1))) {
            Some(p) => *b = p[(a & (PAGE - 1)) as usize],
            None => return false,
        }
    }
    true
}

fn write_bytes(pages: &mut Pages, addr: u64, data: &[u8]) -> bool {
    for (i, b) in data.iter().enumerate() {
        let a = addr + i as u64;
        match pages.get_mut(&(a & !(PAGE - 1))) {
            Some(p) => p[(a & (PAGE - 1)) as usize] = *b,
            None => return false,
        }
    }
    true
}

/// A texture descriptor: eight dwords (SQ_IMG_RSRC_WORD0..7 of GFX10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TSharp(pub [u32; 8]);

impl TSharp {
    /// All zero, or no base address: the slot is not bound.
    pub fn is_null(&self) -> bool {
        self.base_field() == 0
    }
    /// The 40-bit base address field as an address (words 0 and 1 bits 7:0, shifted left by 8).
    /// For a surface in an X mode its low byte is the pipe-bank XOR, not address bits.
    pub fn base_field(&self) -> u64 {
        (((self.0[1] & 0xff) as u64) << 32 | self.0[0] as u64) << 8
    }
    pub fn format(&self) -> u32 {
        self.0[1] >> 20 & 0x1ff
    }
    pub fn width(&self) -> u32 {
        (self.0[1] >> 30 | (self.0[2] & 0xfff) << 2) + 1
    }
    pub fn height(&self) -> u32 {
        (self.0[2] >> 14 & 0x3fff) + 1
    }
    pub fn dst_sel(&self) -> u32 {
        self.0[3] & 0xfff
    }
    pub fn base_level(&self) -> u32 {
        self.0[3] >> 12 & 0xf
    }
    pub fn last_level(&self) -> u32 {
        self.0[3] >> 16 & 0xf
    }
    pub fn tile_mode(&self) -> u32 {
        self.0[3] >> 20 & 0x1f
    }
    /// 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array, 14 and 15 multisampled.
    pub fn ty(&self) -> u32 {
        self.0[3] >> 28
    }
    /// Last depth plane of a 3D texture, last layer of an array or cube.
    pub fn depth(&self) -> u32 {
        self.0[4] & 0x1fff
    }
    pub fn base_array(&self) -> u32 {
        self.0[4] >> 16 & 0x1fff
    }
    pub fn max_mip(&self) -> u32 {
        self.0[5] >> 4 & 0xf
    }
    pub fn compression_en(&self) -> bool {
        self.0[6] >> 21 & 1 != 0
    }

    /// The same descriptor over a copy of the texture at `base` in tile mode `mode`: base
    /// address and SW_MODE replaced, WRITE_COMPRESS_ENABLE and COMPRESSION_EN cleared (the
    /// copy has no metadata surface), every other field kept.
    pub fn retargeted(&self, base: u64, mode: u32) -> TSharp {
        let mut w = self.0;
        w[0] = (base >> 8) as u32;
        w[1] = w[1] & !0xff | (base >> 40) as u32 & 0xff;
        w[3] = w[3] & !(0x1f << 20) | (mode & 0x1f) << 20;
        w[6] &= !(3 << 20);
        TSharp(w)
    }

    /// The texture's memory layout as the descriptor gives it. `levels` is the number of stored
    /// levels, `layers` the number of stored layers where that is more than the view's last.
    pub fn surface(&self, format: &Format, levels: u32, layers: u32) -> Result<Surface, String> {
        let (w, h, mode) = (self.width(), self.height(), self.tile_mode());
        let layers = layers.max(self.depth() + 1);
        let mut s = match self.ty() {
            8 => Surface::new_2d(mode, format, w, 1, 1, levels),
            9 => Surface::new_2d(mode, format, w, h, 1, levels),
            10 => Surface::new_3d(mode, format, w, h, self.depth() + 1, levels),
            11 | 13 => Surface::new_2d(mode, format, w, h, layers, levels),
            12 => Surface::new_2d(mode, format, w, 1, layers, levels),
            14 | 15 => return Err("multisampled".into()),
            t => return Err(format!("T# type {t}")),
        };
        if x_mode(mode) {
            s.pipe_bank_xor = self.0[0] & 0xff;
        }
        Layout::new(&s)?;
        Ok(s)
    }
}

fn x_mode(mode: u32) -> bool {
    matches!(mode, tile::Z_X_64KB | tile::R_X_64KB)
}

/// Where a plan says a descriptor or a table pointer is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// User-data words from this one on.
    User(usize),
    /// At a byte offset of a table.
    Table(u32, u64),
}

/// The lines of one program's plan that locate its tables and T#s.
#[derive(Default, Debug)]
pub struct Plan {
    pub tables: BTreeMap<u32, Place>,
    pub images: BTreeMap<u32, Place>,
}

/// The plan file a capture was made with.
#[derive(Default)]
pub struct Plans {
    pub by_hash: BTreeMap<String, Plan>,
    /// The file read, or the files tried.
    pub source: String,
}

fn num(s: &str) -> Result<u64, String> {
    let r = match s.strip_prefix("0x") {
        Some(h) => u64::from_str_radix(h, 16),
        None => s.parse(),
    };
    r.map_err(|_| format!("bad number {s}"))
}

impl Plans {
    pub fn parse(text: &str) -> Result<BTreeMap<String, Plan>, String> {
        let mut out = BTreeMap::new();
        let mut cur: Option<(String, Plan)> = None;
        for line in text.lines() {
            let line = line.split('#').next().unwrap();
            let f: Vec<&str> = line.split_whitespace().collect();
            let place = |at: usize| -> Result<Place, String> {
                match f.get(at) {
                    Some(&"U") => Ok(Place::User(num(f.get(at + 1).ok_or("short plan line")?)? as usize)),
                    Some(&"T") => Ok(Place::Table(num(f.get(at + 1).ok_or("short plan line")?)? as u32, num(f.get(at + 2).ok_or("short plan line")?)?)),
                    _ => Err(format!("plan line without a place: {line}")),
                }
            };
            match (f.first().copied(), &mut cur) {
                (Some("P"), _) => cur = Some((f.get(1).ok_or("P without a hash")?.to_string(), Plan::default())),
                (Some("E"), _) => {
                    if let Some((h, p)) = cur.take() {
                        out.insert(h, p);
                    }
                }
                (Some("T"), Some((_, p))) => {
                    p.tables.insert(num(f.get(1).ok_or("short T line")?)? as u32, place(2)?);
                }
                (Some("X"), Some((_, p))) => {
                    p.images.insert(num(f.get(1).ok_or("short X line")?)? as u32, place(2)?);
                }
                _ => {}
            }
        }
        Ok(out)
    }

    /// The plan file named, or the one beside the captures, or the exported image plans.
    pub fn load(dir: &str, named: Option<&str>) -> Plans {
        let tried: Vec<String> = match named {
            Some(n) => vec![n.to_string()],
            None => vec![format!("{dir}/plans.txt"), "out/capture_plans_images.txt".into()],
        };
        for path in &tried {
            if let Some(by_hash) = std::fs::read_to_string(path).ok().and_then(|t| Plans::parse(&t).ok()) {
                return Plans { by_hash, source: path.clone() };
            }
        }
        Plans { by_hash: BTreeMap::new(), source: tried.join(", ") }
    }
}

/// Where the replay puts a texture.
#[derive(Clone, Debug)]
pub enum Route {
    /// The captured bytes at the T#'s own address.
    InPlace,
    /// A copy in another layout at another address.
    Shadow { base: u64, surface: Surface, why: &'static str },
}

/// One T# of a texture: which levels and layers of it the program sees, and as what format.
#[derive(Clone, Copy, Debug)]
pub struct TView {
    pub id: u32,
    pub tsharp: TSharp,
    pub format: &'static Format,
    pub read: bool,
    pub written: bool,
}

/// One texture of a dispatch: the memory one or more of its T#s name.
#[derive(Clone, Debug)]
pub struct Resource {
    /// The T#'s base address field, which is the address of the texture's ranges.
    pub address: u64,
    pub ids: Vec<u32>,
    /// The T#s over this memory, in the manifest's order. Two of them can differ in everything
    /// but the layout: a program that reads one level of a mip chain and writes the next has
    /// two T#s with the same base address and different BASE_LEVEL.
    pub views: Vec<TView>,
    /// The texture as the T# lays it out.
    pub guest: Surface,
    pub before: Range,
    pub before_surface: Surface,
    pub after: Option<(Range, Surface)>,
    pub read: bool,
    pub written: bool,
    pub route: Route,
}

impl Resource {
    pub fn route_text(&self) -> String {
        match &self.route {
            Route::InPlace => "in place".into(),
            Route::Shadow { base, surface, why } => format!("shadow copy in {} at {base:#x} ({why})", tile::mode_name(surface.mode)),
        }
    }

    /// The bytes of the shadow copy, from the texture's `before` bytes.
    pub fn shadow_bytes(&self, before: &[u8]) -> Result<Vec<u8>, String> {
        let Route::Shadow { surface, .. } = &self.route else { return Err("not a shadow".into()) };
        let total = Layout::new(surface)?.total_size as usize;
        if self.before_surface == *surface {
            let mut v = before[..before.len().min(total)].to_vec();
            v.resize(total, 0);
            return Ok(v);
        }
        tile::tile(surface, &tile::detile(&self.before_surface, before)?)
    }

    /// The T# the program stores through (the first, if it has several over this texture).
    pub fn written_view(&self) -> Option<&TView> {
        self.views.iter().find(|v| v.written)
    }

    /// The surface the replay's own copy of the texture has.
    pub fn replay_surface(&self) -> &Surface {
        match &self.route {
            Route::InPlace => &self.guest,
            Route::Shadow { surface, .. } => surface,
        }
    }
}

fn layout_surface(guest: &Surface, layout: Option<&str>) -> Result<Surface, String> {
    match layout {
        Some("guest") => Ok(guest.clone()),
        Some("linear") => Ok(guest.with_mode(tile::LINEAR)),
        other => Err(format!("image range layout {other:?}")),
    }
}

/// Decides the route of every texture of the capture and gives each shadow copy an address.
pub fn place(c: &Capture, shadow_mode: u32) -> Result<Vec<Resource>, String> {
    let mut out: Vec<Resource> = Vec::new();
    for img in c.images.iter().filter(|i| !i.null && i.access != "q") {
        let id = img.id;
        let t = TSharp(*c.tsharp.get(&id).ok_or(format!("image {id} has no tsharp line"))?);
        if t.is_null() {
            return Err(format!("image {id} has a null T# and is not marked null"));
        }
        // The image line restates the T#; a line that says otherwise describes another texture.
        let said = [("type", img.ty, t.ty()), ("format", img.format, t.format()), ("tile", img.tile, t.tile_mode()), ("width", img.width, t.width()), ("height", img.height, t.height())];
        if let Some((name, Some(line), is)) = said.into_iter().find(|(_, line, is)| line.is_some_and(|l| l != *is)) {
            return Err(format!("image {id}: its image line says {name} {line}, its T# {is}"));
        }
        let format = tile::format(t.format()).ok_or(format!("image {id}: format {} has no layout here", t.format()))?;
        let levels = img.levels.map_or(0, |l| l.2).max(t.max_mip() + 1).max(t.last_level() + 1);
        let address = t.base_field();
        let range = |after: bool| c.ranges.iter().find(|r| r.kind == "image" && r.after == after && r.addr == address);
        let before = range(false).ok_or(format!("image {id} has no before range at {address:#x}"))?.clone();
        // An array's descriptor names the view's last layer; the range holds every stored layer.
        let mut guest = t.surface(format, levels, 1).map_err(|e| format!("image {id}: {e}"))?;
        if !guest.volume && matches!(t.ty(), 11 | 12 | 13) {
            let one = Layout::new(&layout_surface(&Surface { layers: 1, ..guest.clone() }, before.layout.as_deref())?)?;
            guest = t.surface(format, levels, (before.size / one.slice_size.max(1)) as u32)?;
        }
        let fits = |r: &Range, s: &Surface| -> Result<(), String> {
            let need = Layout::new(s)?.used_size();
            if r.size < need {
                return Err(format!("image {id}: the {} range holds {} bytes, its layout needs {need}", if r.after { "after" } else { "before" }, r.size));
            }
            Ok(())
        };
        let before_surface = layout_surface(&guest, before.layout.as_deref())?;
        fits(&before, &before_surface)?;
        // A linear delivery is placed by this reader's own linear layout, so it must be the
        // layout the hook wrote: the image line gives its row length.
        let pitch = Layout::new(&before_surface)?.mips[0].pitch;
        if before.layout.as_deref() == Some("linear") && img.pitch.is_some_and(|p| p != pitch) {
            return Err(format!("image {id}: delivered linear with rows of {} elements, the linear layout has {pitch}", img.pitch.unwrap()));
        }
        // The pipe-bank XOR of an X-mode surface is in the low byte of the base address field,
        // which is also the address the range is recorded at. Whether guest bytes then start at
        // the 64 KiB boundary or at that address is not defined by the capture contract.
        if x_mode(guest.mode) && guest.pipe_bank_xor != 0 && before.layout.as_deref() == Some("guest") {
            return Err(format!("image {id}: an X-mode T# with pipe-bank XOR {:#x} delivered as guest bytes: where they start is not defined", guest.pipe_bank_xor));
        }
        let written = img.access.contains('w');
        let view = TView { id, tsharp: t, format, read: img.access.contains('r'), written };
        let after = match written {
            true => {
                let r = range(true).ok_or(format!("image {id} is written and has no after range"))?.clone();
                let s = layout_surface(&guest, r.layout.as_deref())?;
                fits(&r, &s)?;
                Some((r, s))
            }
            false => None,
        };
        if let Some(have) = out.iter_mut().find(|r| r.address == address) {
            if have.guest != guest {
                return Err(format!("images {} and {id} name the same memory with different layouts", have.ids[0]));
            }
            have.ids.push(id);
            have.views.push(view);
            have.read |= img.access.contains('r');
            have.written |= written;
            if have.after.is_none() {
                have.after = after;
            }
            continue;
        }
        let compressed = t.compression_en() || img.compressed == Some(true);
        let why = if before.layout.as_deref() == Some("linear") {
            Some("its bytes were delivered linear")
        } else if !tile::same_on_every_gfx10(guest.mode) {
            Some("its tile mode is laid out for 16 pipes")
        } else if compressed {
            Some("COMPRESSION_EN is set")
        } else {
            None
        };
        // A 1D texture is linear on every part.
        let mode = if matches!(t.ty(), 8 | 12) { tile::LINEAR } else { shadow_mode };
        let route = match why {
            None => Route::InPlace,
            Some(why) => Route::Shadow { base: 0, surface: guest.with_mode(mode), why },
        };
        out.push(Resource { address, ids: vec![id], views: vec![view], guest, before, before_surface, after, read: img.access.contains('r'), written, route });
    }
    // Shadow copies go above everything the capture holds, each at a 64 KiB boundary of its
    // own (the alignment a base address needs in any mode) with a gap after it.
    let top = c.ranges.iter().map(|r| r.addr + r.size).max().unwrap_or(GUEST_START);
    let mut next = (top + (1 << 24)).next_multiple_of(1 << 24);
    for r in &mut out {
        if let Route::Shadow { base, surface, .. } = &mut r.route {
            let size = Layout::new(surface)?.total_size;
            if next + size > (GUEST_START + GUEST_SIZE).min(1 << 48) {
                return Err("no room for a shadow copy in the guest address range".into());
            }
            *base = next;
            next = (next + size + (1 << 16)).next_multiple_of(1 << 16);
        }
    }
    Ok(out)
}

fn table_address(c: &Capture, plan: &Plan, id: u32, pages: &Pages, depth: u32) -> Result<u64, String> {
    let at = match plan.tables.get(&id).ok_or(format!("the plan has no table {id}"))? {
        Place::User(w) => {
            let ud = |i: usize| c.user_data.get(i).copied().ok_or(format!("table {id}: no user-data word {i}"));
            ud(*w)? as u64 | (ud(w + 1)? as u64) << 32
        }
        Place::Table(parent, offset) => {
            if depth > 8 {
                return Err("table chain too deep".into());
            }
            let p = table_address(c, plan, *parent, pages, depth + 1)?;
            let mut b = [0u8; 8];
            if !read_bytes(pages, p + offset, &mut b) {
                return Err(format!("table {id}: its pointer at {:#x} is not in the capture", p + offset));
            }
            u64::from_le_bytes(b)
        }
    };
    if let Some(&said) = c.tables.get(&id) {
        if said != at {
            return Err(format!("table {id} is at {at:#x} by the plan and at {said:#x} by the manifest"));
        }
    }
    Ok(at)
}

/// Checks every T# the plan locates against the manifest's `tsharp` line, and points those of
/// shadow copies at the copy: in the table page the program loads it from, or in the user data.
/// Without a plan nothing is checked; that is an error only if a shadow copy needs its T# found.
pub fn patch_descriptors(c: &Capture, resources: &[Resource], plans: &Plans, pages: &mut Pages, user_data: &mut [u32]) -> Result<(), String> {
    let shadows = resources.iter().any(|r| matches!(r.route, Route::Shadow { .. }));
    let Some(plan) = plans.by_hash.get(&c.hash) else {
        if shadows {
            return Err(format!("no plan for {} in {}: the T# of a shadow copy cannot be located", c.hash, plans.source));
        }
        return Ok(());
    };
    for img in &c.images {
        let id = img.id;
        let Some(said) = c.tsharp.get(&id) else { continue };
        let place = plan.images.get(&id).ok_or(format!("the plan has no image {id}"))?;
        let (mut found, mut at) = ([0u32; 8], 0u64);
        match *place {
            Place::User(w) => {
                let ud = c.user_data.get(w..w + 8).ok_or(format!("image {id}: user data ends before word {}", w + 8))?;
                found.copy_from_slice(ud);
            }
            Place::Table(table, offset) => {
                at = table_address(c, plan, table, pages, 0)? + offset;
                let mut b = [0u8; 32];
                if !read_bytes(pages, at, &mut b) {
                    return Err(format!("image {id}: its T# at {at:#x} is not in the capture"));
                }
                for (w, d) in found.iter_mut().zip(b.chunks_exact(4)) {
                    *w = u32::from_le_bytes(d.try_into().unwrap());
                }
            }
        }
        if found != *said {
            return Err(format!("image {id}: the T# at the plan's place is {found:08x?}, the tsharp line says {said:08x?}"));
        }
        let Some(Route::Shadow { base, surface, .. }) = resources.iter().find(|r| r.ids.contains(&id)).map(|r| &r.route) else { continue };
        let new = TSharp(found).retargeted(*base, surface.mode).0;
        match *place {
            Place::User(w) => user_data.get_mut(w..w + 8).ok_or("user data was cut short")?.copy_from_slice(&new),
            Place::Table(..) => {
                let bytes: Vec<u8> = new.iter().flat_map(|w| w.to_le_bytes()).collect();
                write_bytes(pages, at, &bytes);
            }
        }
    }
    Ok(())
}

/// A written image after the replay, next to the emulator's.
pub struct ImageResult {
    pub ids: Vec<u32>,
    pub tsharp: TSharp,
    pub format: &'static Format,
    pub route: String,
    /// Plain levels: what the iGPU left, what the emulator's run left, what both started from.
    pub native: Vec<Level>,
    pub kyty: Vec<Level>,
    pub before: Vec<Level>,
}

/// A read image: what a sampling site can have seen.
pub struct ReadImage {
    pub tsharp: TSharp,
    pub format: &'static Format,
    pub levels: Vec<Level>,
}

/// What the program's code says about how its image results can differ between two GPUs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Traits {
    /// It has sampling sites and a sampler with bilinear filtering.
    pub bilinear: bool,
    /// It packs three floats into a 5_9_9_9 dword by hand (the shared-exponent bias literal).
    pub packs_rgb9e5: bool,
    /// It computes in floating point or samples. A program that does neither stores what it
    /// loaded (or integers), and what it loaded goes back into the same format without loss.
    pub float_work: bool,
}

/// XY_MAG_FILTER and XY_MIN_FILTER of S# word 2: any value but point.
fn filters(word2: u32) -> bool {
    word2 >> 20 & 0xf != 0
}

pub fn traits(c: &Capture) -> Traits {
    let Ok(bytes) = std::fs::read(format!("out/cs/{}.bin", c.hash)) else { return Traits::default() };
    let code: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    let insts = amd_direct::isa::decode(&code).0;
    let samples = insts.iter().any(|(_, i)| i.name().starts_with("image_sample"));
    // The game's immediate samplers put the filter word in a register with a literal move; the
    // two filtering words of the corpus are 0x6500000 and 0xa500000.
    let immediate = insts.iter().any(|(_, i)| i.literal.is_some_and(|l| l & 0xf00f_ffff == 0 && filters(l) && l >> 24 != 0));
    let captured = c.ssharp.values().any(|s| filters(s[2]));
    let float_work = samples || insts.iter().any(|(_, i)| ["_f16", "_f32", "_f64", "image_gather"].iter().any(|k| i.name().contains(k)));
    Traits { bilinear: samples && (immediate || captured), packs_rgb9e5: insts.iter().any(|(_, i)| i.literal == Some(0x0780_4000)), float_work }
}

/// The format a written image's elements are compared and shown as: the T#'s, except that a
/// 32-bit integer target of a program that packs 5_9_9_9 by hand holds 5_9_9_9 elements.
pub fn stored_format(format: &'static Format, tr: &Traits) -> &'static Format {
    if tr.packs_rgb9e5 && matches!(format.number, 20 | 21) {
        return tile::format(132).unwrap();
    }
    format
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CompStat {
    pub worst: f64,
    pub sum: f64,
}

#[derive(Clone, Debug, Default)]
pub struct SliceDiff {
    pub level: u32,
    pub slice: u32,
    pub texels: usize,
    pub differing: usize,
    pub comps: [CompStat; 4],
}

#[derive(Clone, Debug)]
pub struct ImageDiff {
    /// The format the elements were read as.
    pub format: &'static Format,
    pub ncomp: usize,
    /// One entry per level and layer (or depth plane).
    pub slices: Vec<SliceDiff>,
    pub texels: usize,
    pub differing: usize,
    /// Elements whose bits differ and whose components are no distance apart: another NaN,
    /// a zero of the other sign, or a 5_9_9_9 value written with another exponent.
    pub nan_only: usize,
    /// Per component, in units of the stored format, over all levels and layers.
    pub comps: [CompStat; 4],
    /// Elements with a component more than one unit apart.
    pub over_one: usize,
    /// Of those, the ones outside the filtering tolerance, and the largest difference as a
    /// fraction of it. Only when a tolerance applies.
    pub over_tolerance: usize,
    pub worst_fraction: f64,
    /// Elements the emulator's run changed.
    pub changed_by_kyty: usize,
}

/// What one unit of a format's stored components is.
pub fn unit_name(format: &Format) -> &'static str {
    match format.kind {
        Kind::Float => "ulp of the stored floats",
        Kind::SharedExponent => "steps of the 9-bit mantissas",
        Kind::Unorm | Kind::Snorm | Kind::Srgb => "steps of the normalized fields",
        Kind::BlockCompressed => "blocks",
        _ => "integer steps",
    }
}

fn raw(element: &[u8]) -> u128 {
    let mut b = [0u8; 16];
    b[..element.len()].copy_from_slice(element);
    u128::from_le_bytes(b)
}

/// Distance of two elements per component in units of the stored format: steps of an integer
/// or normalized field, units in the last place of a float field, and for 5_9_9_9 mantissa
/// steps at the larger of the two exponents. A NaN against a NaN is no distance, a NaN against
/// a number an infinite one.
pub fn unit_distance(format: &Format, a: &[u8], b: &[u8]) -> [f64; 4] {
    let mut out = [0.0; 4];
    let (ra, rb) = (raw(a), raw(b));
    match format.kind {
        Kind::SharedExponent => {
            let (ea, eb) = ((ra >> 27) as i32 & 31, (rb >> 27) as i32 & 31);
            let e = ea.max(eb);
            for (i, o) in out.iter_mut().take(3).enumerate() {
                let m = |r: u128, own: i32| ((r >> (9 * i)) as u32 & 0x1ff) as f64 * 2f64.powi(own - e);
                *o = (m(ra, ea) - m(rb, eb)).abs();
            }
        }
        Kind::BlockCompressed => out[0] = (a != b) as u32 as f64,
        _ => {
            for (o, comp) in out.iter_mut().zip(format.comps) {
                let mask = (1u64 << comp.bits) - 1;
                let (va, vb) = ((ra >> comp.shift) as u64 & mask, (rb >> comp.shift) as u64 & mask);
                let top = 1u64 << (comp.bits - 1);
                *o = match format.kind {
                    Kind::Float if comp.bits >= 16 => {
                        // Sign and magnitude; the exponent field is all ones for infinities and NaNs.
                        let mant = if comp.bits == 16 { 10 } else { 23 };
                        let nan = |v: u64| (v & (top - 1)) >> mant == (1 << (comp.bits - 1 - mant)) - 1 && v & ((1 << mant) - 1) != 0;
                        let key = |v: u64| if v & top != 0 { -((v & (top - 1)) as i64) } else { v as i64 };
                        match (nan(va), nan(vb)) {
                            (true, true) => 0.0,
                            (false, false) => (key(va) - key(vb)).abs() as f64,
                            _ => f64::INFINITY,
                        }
                    }
                    Kind::Snorm | Kind::Sscaled | Kind::Sint => {
                        let s = |v: u64| if v & top != 0 { v as i64 - (1i64 << comp.bits) } else { v as i64 };
                        (s(va) - s(vb)).abs() as f64
                    }
                    _ => (va as i64 - vb as i64).abs() as f64,
                };
            }
        }
    }
    out
}

/// How far the components of a texture's level vary around each texel: the largest spread
/// (maximum less minimum) of any component within `radius` texels. This is what a difference
/// in filter weights multiplies.
pub struct Spread {
    width: u32,
    height: u32,
    pub radius: u32,
    values: Vec<f32>,
}

impl Spread {
    pub fn of(format: &Format, level: &Level, slice: u32, radius: u32) -> Option<Spread> {
        if !format.viewable() || slice >= level.slices {
            return None;
        }
        let (w, h) = (level.cols as usize, level.rows as usize);
        let texels: Vec<[f32; 4]> = level.slice(slice).chunks_exact(format.bytes as usize).map(|e| format.decode(e).unwrap()).collect();
        let r = radius as usize;
        let mut values = vec![0f32; w * h];
        let mut rows = vec![(0f32, 0f32); w * h];
        for comp in 0..format.comps.len().min(4) {
            // Minimum and maximum along rows, then along columns.
            for y in 0..h {
                for x in 0..w {
                    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                    for k in x.saturating_sub(r)..(x + r + 1).min(w) {
                        let v = texels[y * w + k][comp];
                        if v.is_finite() {
                            (lo, hi) = (lo.min(v), hi.max(v));
                        }
                    }
                    rows[y * w + x] = (lo, hi);
                }
            }
            for y in 0..h {
                for x in 0..w {
                    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                    for k in y.saturating_sub(r)..(y + r + 1).min(h) {
                        let (a, b) = rows[k * w + x];
                        (lo, hi) = (lo.min(a), hi.max(b));
                    }
                    if hi >= lo {
                        values[y * w + x] = values[y * w + x].max(hi - lo);
                    }
                }
            }
        }
        Some(Spread { width: level.cols, height: level.rows, radius, values })
    }

    /// At a position given as fractions of the width and height.
    fn at(&self, u: f64, v: f64) -> f32 {
        let x = ((u * self.width as f64) as u32).min(self.width - 1);
        let y = ((v * self.height as f64) as u32).min(self.height - 1);
        self.values[(y * self.width + x) as usize]
    }
}

/// One filter-weight step per axis: the iGPU places a bilinear sample in steps of 1/256 texel.
pub const WEIGHT_STEPS: f64 = 2.0 / 256.0;

/// Compares the levels of a written image element by element. With `spreads` (one per sampled
/// input) an element more than one unit apart is still within tolerance if its difference in
/// value, beyond one unit, is at most `WEIGHT_STEPS` of the largest input spread at the same
/// place of the picture.
pub fn compare(format: &'static Format, native: &[Level], kyty: &[Level], before: &[Level], spreads: Option<&[Spread]>) -> ImageDiff {
    let n = format.bytes as usize;
    let ncomp = if matches!(format.kind, Kind::SharedExponent) { 3 } else { format.comps.len().clamp(1, 4) };
    let mut d = ImageDiff { format, ncomp, slices: Vec::new(), texels: 0, differing: 0, nan_only: 0, comps: Default::default(), over_one: 0, over_tolerance: 0, worst_fraction: 0.0, changed_by_kyty: 0 };
    for (index, (a, b)) in native.iter().zip(kyty).enumerate() {
        let per = a.slice_bytes();
        for z in 0..a.slices.min(b.slices) {
            let mut s = SliceDiff { level: index as u32, slice: z, texels: per / n, ..Default::default() };
            let (sa, sb) = (a.slice(z), b.slice(z));
            if let Some(c) = before.get(index).filter(|c| c.slices > z && c.slice_bytes() == per) {
                d.changed_by_kyty += c.slice(z).chunks_exact(n).zip(sb.chunks_exact(n)).filter(|(x, y)| x != y).count();
            }
            if sa != sb {
                for (i, (x, y)) in sa.chunks_exact(n).zip(sb.chunks_exact(n)).enumerate() {
                    if x == y {
                        continue;
                    }
                    let u = unit_distance(format, x, y);
                    s.differing += 1;
                    if u.iter().all(|&v| v == 0.0) {
                        d.nan_only += 1;
                        continue;
                    }
                    for (c, v) in u.iter().enumerate() {
                        s.comps[c].worst = s.comps[c].worst.max(*v);
                        s.comps[c].sum += if v.is_finite() { *v } else { 0.0 };
                    }
                    let most = u.iter().cloned().fold(0.0, f64::max);
                    if most <= 1.0 {
                        continue;
                    }
                    d.over_one += 1;
                    let Some(spreads) = spreads else { continue };
                    let (px, py) = (i % a.cols as usize, i / a.cols as usize);
                    let (fu, fv) = ((px as f64 + 0.5) / a.cols as f64, (py as f64 + 0.5) / a.rows as f64);
                    let allowed = WEIGHT_STEPS * spreads.iter().map(|s| s.at(fu, fv)).fold(0f32, f32::max) as f64;
                    let fraction = match (format.decode(x), format.decode(y)) {
                        (Some(vx), Some(vy)) => (0..4)
                            .filter(|&c| u[c] > 1.0)
                            .map(|c| {
                                // The difference in value, less the one unit a store may round by.
                                let beyond = (vx[c] as f64 - vy[c] as f64).abs() * (u[c] - 1.0) / u[c];
                                if beyond == 0.0 {
                                    0.0
                                } else if allowed > 0.0 && beyond.is_finite() {
                                    beyond / allowed
                                } else {
                                    f64::INFINITY
                                }
                            })
                            .fold(0.0, f64::max),
                        _ => f64::INFINITY,
                    };
                    d.worst_fraction = d.worst_fraction.max(fraction);
                    if fraction > 1.0 {
                        d.over_tolerance += 1;
                    }
                }
            }
            d.texels += s.texels;
            d.differing += s.differing;
            for c in 0..4 {
                d.comps[c].worst = d.comps[c].worst.max(s.comps[c].worst);
                d.comps[c].sum += s.comps[c].sum;
            }
            d.slices.push(s);
        }
    }
    d
}

fn amount(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if !v.is_finite() {
        "inf".into()
    } else if v >= 100.0 || v.fract() == 0.0 {
        format!("{v:.0}")
    } else if v >= 0.01 {
        format!("{v:.3}")
    } else {
        format!("{v:.2e}")
    }
}

impl ImageDiff {
    /// "worst X 2 Y 1 Z 3 W 0, mean X 0.012 ..., <unit>".
    pub fn numbers(&self) -> String {
        let names = ["X", "Y", "Z", "W"];
        let list = |f: &dyn Fn(&CompStat) -> f64| (0..self.ncomp).map(|c| format!("{} {}", names[c], amount(f(&self.comps[c])))).collect::<Vec<_>>().join(" ");
        format!("worst {}, mean {} ({})", list(&|c| c.worst), list(&|c| c.sum / self.texels.max(1) as f64), unit_name(self.format))
    }

    /// The levels and layers that differ, when the image has more than one.
    pub fn where_text(&self) -> String {
        if self.slices.len() <= 1 {
            return String::new();
        }
        let bad: Vec<String> = self.slices.iter().filter(|s| s.differing != 0).map(|s| format!("level {} layer {}: {} of {}", s.level, s.slice, s.differing, s.texels)).collect();
        format!("; {} levels and layers, differing: {}", self.slices.len(), if bad.is_empty() { "none".into() } else { bad.join(", ") })
    }
}

pub struct Verdict {
    /// identical | nan | rounding | filtering | differs
    pub status: &'static str,
    pub text: String,
    pub diff: ImageDiff,
    /// The format the elements were compared as.
    pub format: &'static Format,
}

/// The texels of a sampled input that one texel of the output can depend on are taken to lie
/// within two output texels' worth of input texels plus one, around the same place of the
/// picture.
fn radius(input: &Level, output: &Level) -> u32 {
    2 * (input.cols.div_ceil(output.cols.max(1))).max(input.rows.div_ceil(output.rows.max(1))).max(1) + 1
}

/// Why a difference of one unit cannot be a store that rounds differently, if so: the stored
/// format has nothing to round (integers, compressed blocks), or the program only moves texels
/// between images of one format. sRGB is left out of the second case: its transfer function
/// is applied on the way in and on the way out, and two GPUs need not round it alike.
fn no_rounding(img: &ImageResult, format: &Format, reads: &[ReadImage], tr: &Traits) -> Option<&'static str> {
    if matches!(format.kind, Kind::Uint | Kind::Sint | Kind::BlockCompressed) {
        return Some("the stored format has nothing a store could round");
    }
    if !tr.float_work && format.kind != Kind::Srgb && reads.iter().any(|r| r.format.number == img.format.number) {
        return Some("the program computes nothing in floating point and reads the format it writes, so every stored value is exact");
    }
    None
}

/// Compares one written image and says in which class the result falls.
pub fn judge(img: &ImageResult, reads: &[ReadImage], tr: &Traits) -> Verdict {
    let format = stored_format(img.format, tr);
    let mut diff = compare(format, &img.native, &img.kyty, &img.before, None);
    let whole = format!("{} texels, {} changed by the emulator's run", diff.texels, diff.changed_by_kyty);
    let exact = no_rounding(img, format, reads, tr);
    let (status, text) = if diff.differing == 0 {
        ("identical", format!("identical ({whole})"))
    } else if diff.differing == diff.nan_only {
        ("nan", format!("{} of {} texels hold the same values in other bits (another NaN, a zero of the other sign, or a 5_9_9_9 value with another exponent), nothing else differs", diff.differing, diff.texels))
    } else if let (0, Some(why)) = (diff.over_one, exact) {
        ("differs", format!("DIFFERENT: {} of {} texels differ, none by more than one unit, and {why}; {}{}", diff.differing, diff.texels, diff.numbers(), diff.where_text()))
    } else if diff.over_one == 0 {
        ("rounding", format!("within one unit of the stored format: {} of {} texels differ; {}{}", diff.differing, diff.texels, diff.numbers(), diff.where_text()))
    } else {
        let mut filtered = None;
        if tr.bilinear {
            let out0 = &img.native[img.tsharp.base_level().min(img.native.len() as u32 - 1) as usize];
            let spreads: Vec<Spread> = reads
                .iter()
                .filter_map(|r| {
                    let level = r.levels.get(r.tsharp.base_level() as usize)?;
                    Spread::of(r.format, level, r.tsharp.base_array().min(level.slices - 1), radius(level, out0))
                })
                .collect();
            if !spreads.is_empty() {
                diff = compare(format, &img.native, &img.kyty, &img.before, Some(&spreads));
                filtered = Some(spreads.iter().map(|s| s.radius).max().unwrap());
            }
        }
        match filtered {
            Some(r) if diff.over_tolerance == 0 => (
                "filtering",
                format!(
                    "within the filtering tolerance: {} of {} texels differ, {} by more than one unit; {}; the largest is {:.2} of the tolerance (2/256 of the spread of the sampled image within {r} texels, beyond one unit){}",
                    diff.differing,
                    diff.texels,
                    diff.over_one,
                    diff.numbers(),
                    diff.worst_fraction,
                    diff.where_text()
                ),
            ),
            Some(r) => (
                "differs",
                format!(
                    "DIFFERENT: {} of {} texels differ, {} beyond the filtering tolerance (2/256 of the spread of the sampled image within {r} texels, beyond one unit); {}{}",
                    diff.differing,
                    diff.texels,
                    diff.over_tolerance,
                    diff.numbers(),
                    diff.where_text()
                ),
            ),
            None => ("differs", format!("DIFFERENT: {} of {} texels differ, {} by more than one unit; {}{}", diff.differing, diff.texels, diff.over_one, diff.numbers(), diff.where_text())),
        }
    };
    Verdict { status, text, diff, format }
}

/// "640x360 16_16_16_16_FLOAT 64KB_R_X".
pub fn describe(t: &TSharp, format: &Format) -> String {
    let size = match t.ty() {
        9 => format!("{}x{}", t.width(), t.height()),
        _ => format!("{}x{}x{}", t.width(), t.height(), t.depth() + 1),
    };
    let levels = match (t.max_mip(), t.base_level(), t.last_level()) {
        (0, ..) => String::new(),
        (n, a, b) if a == b => format!(" level {a} of {}", n + 1),
        (n, a, b) => format!(" levels {a}-{b} of {}", n + 1),
    };
    format!("{size} {} {}{levels}", format.name, tile::mode_name(t.tile_mode()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tsharp_fields_and_retarget() {
        // 1280x720 16_16_16_16_FLOAT, 64KB_R_X, compressed with metadata at 0x10_1200_0000,
        // at 0xfb90000000, built field by field.
        let (base, meta) = (0xfb_9000_0000u64, 0x10_1200_0000u64);
        let t = TSharp([
            (base >> 8) as u32,
            (base >> 40) as u32 | 71 << 20 | (1279 & 3) << 30,
            1279 >> 2 | 719 << 14,
            0xfac | 0x1b << 20 | 9 << 28,
            0,
            7 << 20,
            1 << 21 | 1 << 20 | ((meta >> 8) as u32 & 0xff) << 24,
            (meta >> 16) as u32,
        ]);
        assert_eq!((t.base_field(), t.format(), t.width(), t.height(), t.tile_mode(), t.ty()), (base, 71, 1280, 720, 0x1b, 9));
        assert!(t.compression_en() && !t.is_null());
        let s = t.retargeted(0x10_2345_0000, tile::LINEAR);
        assert_eq!((s.base_field(), s.tile_mode(), s.compression_en(), s.0[6] >> 20 & 1), (0x10_2345_0000, 0, false, 0));
        // Everything else is as it was.
        assert_eq!((s.format(), s.width(), s.height(), s.dst_sel(), s.ty()), (71, 1280, 720, 0xfac, 9));
        assert_eq!((s.0[2], s.0[4], s.0[5], s.0[7], s.0[6] >> 24), (t.0[2], t.0[4], t.0[5], t.0[7], t.0[6] >> 24));
        assert!(TSharp([0; 8]).is_null());
    }

    #[test]
    fn plan_lines() {
        let p = Plans::parse("P 5d22dde2e0bee300\nT 0 U 0 0xb60 0xb68\nT 1 T 0 0xb60 0x96c 0x970\nT 2 U 2 0x0 0x60\nX 0 T 2 0x0 r 2D lz  # x\nX 3 U 8 w 2Da lz\nE\n").unwrap();
        let plan = &p["5d22dde2e0bee300"];
        assert_eq!(plan.tables[&1], Place::Table(0, 0xb60));
        assert_eq!(plan.images[&0], Place::Table(2, 0));
        assert_eq!(plan.images[&3], Place::User(8));
    }

    #[test]
    fn units() {
        let half = tile::format(71).unwrap();
        // 1.0 and the next half float up in X; -0.0 against +0.0 in Y is no distance.
        let a = [0x00, 0x3c, 0x00, 0x80, 0, 0, 0, 0];
        let b = [0x01, 0x3c, 0x00, 0x00, 0, 0, 0, 0];
        assert_eq!(unit_distance(half, &a, &b), [1.0, 0.0, 0.0, 0.0]);
        let shared = tile::format(132).unwrap();
        // The same value with the mantissa halved and the exponent one up; then one step apart.
        let x = (16u32 << 27 | 0x100).to_le_bytes();
        let y = (17u32 << 27 | 0x080).to_le_bytes();
        let z = (17u32 << 27 | 0x081).to_le_bytes();
        assert_eq!(unit_distance(shared, &x, &y)[0], 0.0);
        assert_eq!(unit_distance(shared, &x, &z)[0], 1.0);
        let unorm = tile::format(56).unwrap();
        assert_eq!(unit_distance(unorm, &[10, 0, 255, 7], &[12, 0, 250, 7]), [2.0, 0.0, 5.0, 0.0]);
    }

    /// Only the base address, the tile mode and the two compression enables change, whatever
    /// else the descriptor holds.
    #[test]
    fn retarget_keeps_every_other_bit() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u32
        };
        let may_change = [0xffff_ffffu32, 0xff, 0, 0x1f << 20, 0, 0, 3 << 20, 0];
        for _ in 0..2000 {
            let t = TSharp(std::array::from_fn(|_| next()));
            let base = (next() as u64 | (next() as u64 & 0xff) << 32) << 8 & !0xffff;
            for mode in [tile::LINEAR, tile::S_64KB] {
                let r = t.retargeted(base, mode);
                for w in 0..8 {
                    assert_eq!((t.0[w] ^ r.0[w]) & !may_change[w], 0, "word {w}");
                }
                assert_eq!((r.base_field(), r.tile_mode(), r.0[6] >> 20 & 3, r.0[0] & 0xff), (base, mode, 0, 0));
                assert_eq!((r.0[7], r.0[6] >> 24), (t.0[7], t.0[6] >> 24), "the metadata address stays");
            }
        }
    }

    fn capture(lines: &[(&str, [u32; 8])], ranges: &[(bool, u64, u64, &str)]) -> Capture {
        let mut c = Capture { hash: "h".into(), version: 2, complete: true, ..Default::default() };
        for (line, t) in lines {
            let f: Vec<&str> = line.split_whitespace().collect();
            let id: u32 = f[0].parse().unwrap();
            c.tsharp.insert(id, *t);
            c.images.push(crate::replay::Image { id, access: f[1].into(), ..Default::default() });
        }
        for &(after, addr, size, layout) in ranges {
            c.ranges.push(Range { after, kind: "image".into(), id: 0, addr, size, status: "ok".into(), offset: 0, layout: Some(layout.into()) });
        }
        c
    }

    /// 640x360 8_8_8_8_UNORM with `levels` stored levels, viewed at `level`.
    fn tsharp(base: u64, mode: u32, levels: u32, level: u32) -> [u32; 8] {
        [(base >> 8) as u32, (base >> 40) as u32 | 56 << 20 | (639 & 3) << 30, 639 >> 2 | 359 << 14, 0xfac | level << 12 | level << 16 | mode << 20 | 9 << 28, 0, (levels - 1) << 4 | 7 << 20, 0, 0]
    }

    fn table_pages(address: u64) -> Pages {
        let mut pages = Pages::new();
        pages.insert(address & !(PAGE - 1), vec![0; PAGE as usize]);
        pages.insert((address & !(PAGE - 1)) + PAGE, vec![0; PAGE as usize]);
        pages
    }

    fn put(pages: &mut Pages, at: u64, t: &[u32; 8]) {
        assert!(write_bytes(pages, at, &t.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()));
    }

    fn get(pages: &Pages, at: u64) -> [u32; 8] {
        let mut b = [0u8; 32];
        assert!(read_bytes(pages, at, &mut b));
        std::array::from_fn(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))
    }

    /// Two T#s over one texture (a level read, the next written), one in a table that straddles
    /// a page boundary and one in the user data, and a third T# that stays in place: both
    /// copies of the first are pointed at the same shadow copy, each keeping its own view, and
    /// nothing else in the table or the user data changes.
    #[test]
    fn every_copy_of_a_shadowed_tsharp_is_patched() {
        let (texture, other, table) = (0x12_3456_0000u64, 0x12_4000_0100u64, 0x10_0000_0fe8u64);
        let (read, written, plain) = (tsharp(texture, tile::R_X_64KB, 3, 0), tsharp(texture, tile::R_X_64KB, 3, 1), tsharp(other, tile::LINEAR, 1, 0));
        let mut c = capture(&[("0 r", read), ("1 w", written), ("2 r", plain)], &[(false, texture, 2 << 20, "guest"), (true, texture, 2 << 20, "guest"), (false, other, 1 << 20, "guest")]);
        c.user_data = vec![table as u32, (table >> 32) as u32, 7, 7];
        c.user_data.extend(written);
        c.user_data.extend([9, 9, 9, 9]);
        let plans = Plans { by_hash: Plans::parse("P h\nT 0 U 0 0x0 0x60\nX 0 T 0 0x8 r 2D lz\nX 1 U 4 w 2D lz\nX 2 T 0 0x30 r 2D lz\nE\n").unwrap(), source: String::new() };
        let resources = place(&c, tile::LINEAR).unwrap();
        assert_eq!(resources.len(), 2);
        let shared = &resources[0];
        assert_eq!((shared.ids.clone(), shared.read, shared.written, shared.views.len()), (vec![0, 1], true, true, 2));
        assert_eq!(shared.written_view().unwrap().tsharp.base_level(), 1);
        let Route::Shadow { base, .. } = shared.route else { panic!("an R_X texture gets a shadow copy") };
        assert!(matches!(resources[1].route, Route::InPlace));
        // Above every range, on a 64 KiB boundary, inside what a T# can address.
        assert!(base >= other + (1 << 20) && base % 65536 == 0 && base < 1 << 48);

        let mut pages = table_pages(table);
        put(&mut pages, table + 8, &read);
        put(&mut pages, table + 0x30, &plain);
        let untouched = pages.clone();
        let mut ud = c.user_data.clone();
        patch_descriptors(&c, &resources, &plans, &mut pages, &mut ud).unwrap();
        let (in_table, in_user) = (TSharp(get(&pages, table + 8)), TSharp(<[u32; 8]>::try_from(&ud[4..12]).unwrap()));
        assert_eq!((in_table.base_field(), in_table.tile_mode(), in_table.base_level(), in_table.max_mip()), (base, tile::LINEAR, 0, 2));
        assert_eq!((in_user.base_field(), in_user.tile_mode(), in_user.base_level(), in_user.max_mip()), (base, tile::LINEAR, 1, 2));
        assert_eq!(get(&pages, table + 0x30), plain);
        assert_eq!((&ud[..4], &ud[12..]), (&c.user_data[..4], &c.user_data[12..]));
        // Outside the 32 bytes of the patched T# the table pages are as they were.
        for (page, bytes) in &pages {
            for (k, (a, b)) in bytes.iter().zip(&untouched[page]).enumerate() {
                let at = page + k as u64;
                assert!(a == b || (table + 8..table + 40).contains(&at), "byte at {at:#x} changed");
            }
        }

        // A T# at the plan's place that is not the manifest's is refused, in a table and in
        // the user data alike; so is a shadow copy with no plan to find its T# by.
        let mut wrong = table_pages(table);
        put(&mut wrong, table + 8, &written);
        put(&mut wrong, table + 0x30, &plain);
        assert!(patch_descriptors(&c, &resources, &plans, &mut wrong, &mut ud.clone()).unwrap_err().contains("image 0"));
        let mut other_user = c.user_data.clone();
        other_user[5] ^= 1 << 20;
        let moved = Capture { user_data: other_user, tsharp: c.tsharp.clone(), images: c.images.clone(), ranges: c.ranges.clone(), hash: "h".into(), ..Default::default() };
        let mut again = table_pages(table);
        put(&mut again, table + 8, &read);
        put(&mut again, table + 0x30, &plain);
        assert!(patch_descriptors(&moved, &resources, &plans, &mut again, &mut ud.clone()).unwrap_err().contains("image 1"));
        assert!(patch_descriptors(&c, &resources, &Plans::default(), &mut again, &mut ud).unwrap_err().contains("no plan"));
    }

    #[test]
    fn placement_refusals() {
        let base = 0x12_3456_0000u64;
        let rx = tsharp(base, tile::R_X_64KB, 1, 0);
        // A written image needs what it held before: the program need not store everywhere.
        let c = capture(&[("1 w", rx)], &[(true, base, 2 << 20, "guest")]);
        assert!(place(&c, tile::LINEAR).unwrap_err().contains("no before range"));
        let c = capture(&[("1 w", rx)], &[(false, base, 2 << 20, "guest")]);
        assert!(place(&c, tile::LINEAR).unwrap_err().contains("no after range"));
        // A pipe-bank XOR in the base field: guest bytes are refused, a linear delivery (which
        // has no XOR in it) is placed, and its shadow T# has a clean base.
        let mut xored = rx;
        xored[0] |= 0x45;
        let at = TSharp(xored).base_field();
        assert_eq!(at, base | 0x4500);
        let c = capture(&[("1 r", xored)], &[(false, at, 2 << 20, "guest")]);
        assert!(place(&c, tile::LINEAR).unwrap_err().contains("pipe-bank XOR"));
        let c = capture(&[("1 r", xored)], &[(false, at, 2 << 20, "linear")]);
        let r = place(&c, tile::S_64KB).unwrap();
        let Route::Shadow { base: shadow, ref surface, .. } = r[0].route else { panic!() };
        assert_eq!((surface.pipe_bank_xor, surface.mode, shadow % 65536), (0, tile::S_64KB, 0));
        assert_eq!(TSharp(xored).retargeted(shadow, surface.mode).0[0] & 0xff, 0);
        // The low byte of a base in a mode aligned to 256 bytes is address, not XOR.
        let low = tsharp(base + 0x300, tile::S_256B, 1, 0);
        let c = capture(&[("1 r", low)], &[(false, base + 0x300, 2 << 20, "guest")]);
        let r = place(&c, tile::LINEAR).unwrap();
        assert!(matches!(r[0].route, Route::InPlace) && r[0].address == base + 0x300 && r[0].guest.pipe_bank_xor == 0);
        // Two T#s over the same memory that lay it out differently.
        let c = capture(&[("1 r", rx), ("2 r", tsharp(base, tile::S_64KB, 1, 0))], &[(false, base, 2 << 20, "guest")]);
        assert!(place(&c, tile::LINEAR).unwrap_err().contains("different layouts"));
        // Every stored level counts toward the size a range must have and a shadow copy gets.
        let chain = tsharp(base, tile::R_X_64KB, 4, 1);
        let need = Layout::new(&TSharp(chain).surface(tile::format(56).unwrap(), 4, 1).unwrap()).unwrap();
        assert!(need.used_size() > 640 * 360 * 4 + 320 * 180 * 4);
        let c = capture(&[("1 r", chain)], &[(false, base, 640 * 360 * 4, "guest")]);
        assert!(place(&c, tile::LINEAR).unwrap_err().contains("its layout needs"));
        let c = capture(&[("1 r", chain)], &[(false, base, need.total_size, "guest")]);
        let r = place(&c, tile::LINEAR).unwrap();
        let Route::Shadow { ref surface, .. } = r[0].route else { panic!() };
        assert_eq!((surface.levels, Layout::new(surface).unwrap().mips.len()), (4, 4));
    }

    fn level(width: u32, height: u32, texel: impl Fn(u32, u32) -> [u8; 4]) -> Level {
        let data = (0..width * height).flat_map(|i| texel(i % width, i / width)).collect();
        Level { width, height, cols: width, rows: height, slices: 1, bytes: 4, data }
    }

    #[test]
    fn verdicts() {
        let format = tile::format(56).unwrap();
        let t = TSharp([0x100, 56 << 20 | 3 << 30, 15 >> 2 | 15 << 14, 0xfac | 9 << 28, 0, 0, 0, 0]);
        // The sampled image: flat on the left, a ramp of 16 steps per texel on the right.
        let input = level(16, 16, |x, _| [if x < 8 { 100 } else { 100 + 16 * (x as u8 - 8) }; 4]);
        let reads = [ReadImage { tsharp: t, format, levels: vec![input] }];
        let kyty = level(16, 16, |x, y| [x as u8 * 8, y as u8 * 8, 7, 255]);
        let result = |native: Level| ImageResult { ids: vec![1], tsharp: t, format, route: String::new(), native: vec![native], kyty: vec![kyty.clone()], before: vec![level(16, 16, |_, _| [0; 4])] };
        let filtering = Traits { bilinear: true, packs_rgb9e5: false, float_work: true };
        let v = judge(&result(kyty.clone()), &reads, &filtering);
        assert_eq!((v.status, v.diff.changed_by_kyty), ("identical", 256));
        // One step in one component of one texel.
        let one = judge(&result(level(16, 16, |x, y| [x as u8 * 8 + (x == 3 && y == 5) as u8, y as u8 * 8, 7, 255])), &reads, &filtering);
        assert_eq!((one.status, one.diff.differing, one.diff.comps[0].worst, one.diff.over_one), ("rounding", 1, 1.0, 0));
        // Two steps where the sampled image varies by 80 steps within reach (three texels):
        // 2/256 of that is 0.625 of a step, less than the one step beyond the first. Where it
        // spans all 255 steps the allowance is two steps and that step is half of it. Where
        // it is flat there is no allowance at all.
        let ramp = judge(&result(level(16, 16, |x, y| [x as u8 * 8 + 2 * (x == 13 && y == 5) as u8, y as u8 * 8, 7, 255])), &reads, &filtering);
        assert_eq!((ramp.status, ramp.diff.over_one, ramp.diff.over_tolerance), ("differs", 1, 1));
        let wide = [ReadImage { tsharp: t, format, levels: vec![level(16, 16, |x, _| [if x < 8 { 0 } else { 255 }; 4])] }];
        let edge = judge(&result(level(16, 16, |x, y| [x as u8 * 8 + 2 * (x == 9 && y == 5) as u8, y as u8 * 8, 7, 255])), &wide, &filtering);
        assert_eq!((edge.status, edge.diff.over_one, edge.diff.over_tolerance), ("filtering", 1, 0));
        assert!((edge.diff.worst_fraction - 0.5).abs() < 1e-2);
        let flat = judge(&result(level(16, 16, |x, y| [x as u8 * 8 + 3 * (x == 1 && y == 5) as u8, y as u8 * 8, 7, 255])), &reads, &filtering);
        assert_eq!((flat.status, flat.diff.over_tolerance), ("differs", 1));
        // One step is a rounding difference only where something can round: not in an integer
        // format, and not in a program that only moves texels between images of one format.
        let integer = tile::format(60).unwrap();
        let moved = Traits::default();
        let copy = judge(&result(level(16, 16, |x, y| [x as u8 * 8 + (x == 3 && y == 5) as u8, y as u8 * 8, 7, 255])), &reads, &moved);
        assert_eq!((copy.status, copy.diff.differing, copy.diff.over_one), ("differs", 1, 0));
        let converts = [ReadImage { tsharp: t, format: tile::format(130).unwrap(), levels: reads[0].levels.clone() }];
        assert_eq!(judge(&result(level(16, 16, |x, y| [x as u8 * 8 + (x == 3 && y == 5) as u8, y as u8 * 8, 7, 255])), &converts, &moved).status, "rounding");
        let mut ints = result(level(16, 16, |x, y| [x as u8 * 8 + (x == 3 && y == 5) as u8, y as u8 * 8, 7, 255]));
        ints.format = integer;
        assert_eq!(judge(&ints, &[], &filtering).status, "differs");
        // The same values in other bits: a zero of the other sign in a half float.
        let half = tile::format(29).unwrap();
        let mut zero = result(level(16, 16, |x, _| [0, if x == 2 { 0x80 } else { 0 }, 0, 0x3c]));
        (zero.format, zero.kyty) = (half, vec![level(16, 16, |_, _| [0, 0, 0, 0x3c])]);
        let z = judge(&zero, &[], &filtering);
        assert_eq!((z.status, z.diff.differing, z.diff.nan_only), ("nan", 16, 16));
        // A program that does not filter has no such allowance.
        let plain = judge(&result(level(16, 16, |x, y| [x as u8 * 8 + 2 * (x == 9 && y == 5) as u8, y as u8 * 8, 7, 255])), &wide, &Traits::default());
        assert_eq!(plain.status, "differs");
    }
}
