//! Static memory-access plan of every compute program (`isa-access`): which guest memory a
//! program can read or write when it runs natively, so that a capture of one dispatch knows what
//! to save. A forward data-flow pass over the control-flow graph follows every scalar register
//! from its origin (a dispatch-supplied register, a dword loaded from a table or a buffer, the
//! program counter) through moves, 64-bit pointer arithmetic, lane spills (v_writelane_b32 /
//! v_readlane_b32) and joins. From that it derives
//!
//! - the pointer chains behind s_load_*: tables T<n>, each named by where its address comes from,
//!   with the byte window the program reads from it;
//! - the descriptors behind s_buffer_load_*, buffer_*, tbuffer_* and image_*: D<n>, each named by
//!   the table or buffer slot (or user-data registers) it is loaded from, or by the pointer it is
//!   assembled around in registers;
//! - where the addresses of global_load_* / flat_store_* / scratch_load_* and of the ray
//!   intersection instructions come from, with an upper bound on the offset where one follows
//!   from the arithmetic;
//! - the registers the dispatch must set up (user data, ids, m0) as the code reads them.
//!
//! A location is "static" when every hop from the dispatch registers to it is at a constant
//! offset. A scalar load at a register offset still names its table or buffer; what it loads is
//! tracked as "the dwords that load read", so a descriptor taken from an indexed slot keeps its
//! origin and only the index is unknown.
//!
//! Scalar tracking is exact for what it reports: a scalar register write is never masked, every
//! write the pass does not model makes the register unknown, and a join of two different values
//! is unknown. tools/access_check.py tests this by concrete execution along random paths.
//! Vector registers are tracked only to describe address origins: a write under a partial exec
//! mask is treated as a full write, so a vector origin is "what the code last wrote there", not
//! a per-lane proof.
//!
//! The summary goes to stdout, one plan per program to out/access/<hash>.txt. In a plan,
//! locations are written as ud[n] (user-data register n), sN@entry, T<n>+off (dword at that byte
//! offset of table n), D<n>:off (dword in the buffer of descriptor n), T<n>[reg@site]+k and
//! D<n>:[reg@site]+k (dword k of the register-offset load at that code offset), code+off,
//! and<n> / sum<n> (a pointer with tag bits cleared / the sum of two 64-bit values, listed in
//! their own sections).

use super::check::{program_insts, programs};
use super::{Ext, Format, Inst};
use std::collections::{BTreeMap, BTreeSet, HashMap};

const VCC: usize = 106;
const M0: usize = 124;
const NULL: usize = 125;
const EXEC: usize = 126;

// Where a value that is not tracked exactly comes from (a set).
const F_UD: u16 = 1 << 0; // user-data register
const F_ENTRY: u16 = 1 << 1; // other dispatch-supplied scalar register (group id, ...)
const F_TABLE: u16 = 1 << 2; // dword loaded from a table by s_load
const F_SBUF: u16 = 1 << 3; // dword loaded from a buffer by s_buffer_load
const F_CODE: u16 = 1 << 4; // program counter
const F_TID: u16 = 1 << 5; // thread id (vector register at entry)
const F_VBUF: u16 = 1 << 6; // buffer_load / tbuffer_load / buffer_atomic result
const F_IMG: u16 = 1 << 7; // image result
const F_GLOBAL: u16 = 1 << 8; // global_load result
const F_LDS: u16 = 1 << 9; // ds_* result
const F_SCRATCH: u16 = 1 << 10; // scratch_load result
const F_MASK: u16 = 1 << 11; // exec, compare result, carry
const F_JOIN: u16 = 1 << 12; // different values on different paths
const F_CALC: u16 = 1 << 13; // arithmetic the pass does not follow
const F_DYN: u16 = 1 << 14; // loaded through an address that is itself not static
const F_LANE: u16 = 1 << 15; // lane of a vector register that is not a tracked spill slot

fn flag_names(f: u16) -> String {
    let names = [
        "ud", "entry", "table", "sbuf", "pc", "tid", "vbuf", "image", "global", "lds", "scratch", "mask", "join", "calc", "dyn", "lane",
    ];
    let v: Vec<&str> = names.iter().enumerate().filter(|(i, _)| f >> i & 1 == 1).map(|(_, n)| *n).collect();
    if v.is_empty() { "const".into() } else { v.join("|") }
}

/// One 32-bit value with a name.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
enum Atom {
    /// Scalar register n as the dispatch set it.
    Entry(u8),
    /// Vector register n as the dispatch set it.
    VEntry(u8),
    /// Dword at byte offset .1 of table .0.
    Mem(u16, u32),
    /// Dword at byte offset .1 of the buffer described by descriptor .0.
    Buf(u16, u32),
    /// Dword .2 of the s_load at instruction .1, which reads table .0 at a register offset.
    MemX(u16, u32, u8),
    /// Dword .2 of the s_buffer_load at instruction .1, which reads the buffer of descriptor .0
    /// at a register offset.
    BufX(u16, u32, u8),
    /// Low dword of a pointer with tag bits cleared (index into `Prog::ands`); the high dword is
    /// the pointer's own.
    And(u16),
    /// Low and high dword of the 64-bit sum of two tracked 64-bit values (index into `Prog::sums`).
    Sum(u16),
    SumHi(u16),
    /// Low and high half of the address of code dword .0.
    Pc(u32),
    PcHi(u32),
}

impl Atom {
    /// The dword that follows this one in its register file / table / buffer.
    fn next(self) -> Option<Atom> {
        match self {
            Atom::Entry(n) => Some(Atom::Entry(n + 1)),
            Atom::Mem(t, o) => Some(Atom::Mem(t, o.wrapping_add(4))),
            Atom::Buf(d, o) => Some(Atom::Buf(d, o.wrapping_add(4))),
            Atom::MemX(t, s, k) => Some(Atom::MemX(t, s, k + 1)),
            Atom::BufX(d, s, k) => Some(Atom::BufX(d, s, k + 1)),
            Atom::Pc(x) => Some(Atom::PcHi(x)),
            Atom::Sum(i) => Some(Atom::SumHi(i)),
            Atom::PcHi(_) | Atom::SumHi(_) | Atom::VEntry(_) | Atom::And(_) => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SVal {
    Const(u32),
    /// Atom plus a constant.
    Val(Atom, u32),
    /// Atom plus something not constant, with that something's origins.
    Idx(Atom, u16),
    /// Atom shifted or masked by constants: still names the pointer, no longer its address.
    Der(Atom),
    Top(u16),
}
use SVal::{Const, Der, Idx, Top, Val};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VBase {
    None,
    S(Atom),
    /// Result dword .1 of the memory instruction at index .0.
    Load(u32, u8),
}

/// `base + add` when flags is 0 (a constant when base is None); else base plus something that has
/// the origins in flags and is at most `add` as an unsigned number (u32::MAX = no bound known).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct VVal {
    base: VBase,
    add: u32,
    flags: u16,
}

#[derive(Clone, PartialEq)]
struct State {
    s: [SVal; 128],
    v: Vec<VVal>,
    /// Lanes of vector registers holding spilled scalars: (register << 8 | lane) -> value.
    lanes: BTreeMap<u16, SVal>,
}

#[derive(Default)]
struct Node {
    atom: Option<Atom>,
    /// (byte offset, dwords) -> static load sites.
    loads: BTreeMap<(u32, u32), usize>,
    indexed: usize,
    index_flags: u16,
    /// global_load sites that use this pointer as their scalar base, with a vector offset.
    vector_based: usize,
    used: bool,
}

#[derive(Default)]
struct Desc {
    atom: Option<Atom>,
    /// 0 = buffer (V#, 4 dwords), 1 = texture (T#, 8 dwords), 2 = sampler (S#, 4 dwords),
    /// 3 = 4-dword image resource, 4 = buffer descriptor assembled in registers around a pointer.
    class: u8,
    smem: BTreeMap<(u32, u32), usize>,
    smem_indexed: usize,
    smem_index_flags: u16,
    uses: BTreeMap<&'static str, usize>,
    /// Origins of the vector index / offset of buffer_* uses, and of the scalar offset register.
    index_flags: u16,
    max_imm: u32,
    writes: bool,
    reads: bool,
    used: bool,
    /// For a descriptor assembled in registers: how its base follows from the pointer, and the size word.
    built: Option<(Built, SVal)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Built {
    /// Pointer plus a constant.
    Plus(u32),
    /// Pointer plus an offset with these origins.
    Computed(u16),
    /// Pointer shifted or masked by constants.
    Derived,
}

struct FlatSite {
    idx: usize,
    lo: VVal,
    hi: Option<VVal>,
    saddr: Option<(SVal, SVal)>,
    offset: u32,
}

#[derive(Default)]
struct Rec {
    /// (instruction index, category, detail)
    nonstatic: Vec<(usize, String, String)>,
    flat: Vec<FlatSite>,
    /// Sources of the high half of a 48-bit pointer (sign extension of a loaded word).
    ptr_src: Vec<VVal>,
    site_desc: HashMap<usize, u16>,
    /// Origins of the offset register of each scalar load that has one.
    site_index: HashMap<usize, u16>,
    /// (instruction index, what it accesses) for the per-site list of the plan.
    sites: Vec<(usize, String)>,
    /// Entry scalar register -> roles (1 pointer, 2 descriptor word, 4 value).
    entry_roles: BTreeMap<u8, u8>,
    ventry: BTreeSet<u8>,
    m0_writes: BTreeMap<String, usize>,
    m0_entry_read: bool,
    setreg: Vec<String>,
    counts: BTreeMap<&'static str, usize>,
    ds_addtid: usize,
    ds_other: usize,
    addtid_m0: BTreeMap<String, usize>,
    special_src: BTreeMap<u32, usize>,
    bad_targets: usize,
}

struct Prog<'a> {
    insts: &'a [(usize, Inst)],
    ud: u8,
    wave64: bool,
    nodes: Vec<Node>,
    node_ix: HashMap<Atom, u16>,
    descs: Vec<Desc>,
    /// (location, class, constant added to the pointer of a descriptor built in registers).
    desc_ix: HashMap<(Atom, u8, u32), u16>,
    /// Low dwords of the two operands of each tracked 64-bit sum.
    sums: Vec<(Atom, Atom)>,
    sum_ix: HashMap<(Atom, Atom), u16>,
    /// (low dword, mask) of each pointer whose tag bits the code clears.
    ands: Vec<(Atom, u32)>,
    rec: Rec,
    recording: bool,
}

/// How much must be known to evaluate a register offset with these origins.
fn index_class(f: u16) -> &'static str {
    if f & (F_TID | F_VBUF | F_IMG | F_GLOBAL | F_LDS | F_SCRATCH | F_MASK | F_LANE) != 0 {
        "from per-thread data"
    } else if f & F_ENTRY != 0 {
        "from the thread group id"
    } else if f & F_JOIN != 0 {
        "from scalars, path-dependent"
    } else {
        "from scalars (user data / tables / buffers)"
    }
}

fn vconst(c: u32) -> VVal {
    VVal { base: VBase::None, add: c, flags: 0 }
}
fn vtop(f: u16) -> VVal {
    VVal { base: VBase::None, add: u32::MAX, flags: f }
}

/// Smallest 2^k - 1 that is not below x.
fn mask_up(x: u32) -> u32 {
    if x == 0 { 0 } else { u32::MAX >> x.leading_zeros() }
}

fn sat(x: u64) -> u32 {
    x.min(u32::MAX as u64) as u32
}

/// Upper bound of an unsigned 32-bit result from the upper bounds `b` of the sources; `exact[i]`
/// when source i is a constant.
fn op_bound(name: &str, b: &[u32], exact: &[bool]) -> u32 {
    let g = |i: usize| b.get(i).copied().unwrap_or(u32::MAX);
    let k = |i: usize| exact.get(i).copied().unwrap_or(false);
    let (x, y, z) = (g(0) as u64, g(1) as u64, g(2) as u64);
    let shl = |v: u64, by: usize| if k(by) && g(by) < 32 { sat(v << g(by)) } else { u32::MAX };
    let shr = |v: u32, by: usize| if k(by) { v >> (g(by) & 31) } else { v };
    match name {
        "v_mov_b32" => g(0),
        "v_and_b32" => g(0).min(g(1)),
        "v_or_b32" | "v_xor_b32" => mask_up(g(0)) | mask_up(g(1)),
        "v_add_nc_u32" | "v_add_co_u32" => sat(x + y),
        "v_add_co_ci_u32" => sat(x + y + 1),
        "v_mul_lo_u32" | "v_mul_u32_u24" => sat(x * y),
        "v_lshlrev_b32" => shl(y, 0),
        "v_lshrrev_b32" => shr(g(1), 0),
        "v_ashrrev_i32" => if g(1) <= i32::MAX as u32 { shr(g(1), 0) } else { u32::MAX },
        "v_min_u32" => g(0).min(g(1)),
        "v_max_u32" | "v_cndmask_b32" => g(0).max(g(1)),
        "v_min3_u32" => g(0).min(g(1)).min(g(2)),
        "v_max3_u32" => g(0).max(g(1)).max(g(2)),
        "v_med3_u32" => {
            let mut v = [g(0), g(1), g(2)];
            v.sort();
            v[1]
        }
        "v_lshl_add_u32" => sat(shl(x, 1) as u64 + z),
        "v_add_lshl_u32" => shl(x + y, 2),
        "v_lshl_or_b32" => mask_up(shl(x, 1)) | mask_up(g(2)),
        "v_and_or_b32" => mask_up(g(0).min(g(1))) | mask_up(g(2)),
        "v_or3_b32" | "v_xor3_b32" => mask_up(g(0)) | mask_up(g(1)) | mask_up(g(2)),
        "v_add3_u32" => sat(x + y + z),
        "v_mad_u32_u24" => sat(x * y + z),
        "v_bfe_u32" => shr(g(0), 1).min(if k(2) { ((1u64 << (g(2) & 31)) - 1) as u32 } else { u32::MAX }),
        "v_bfi_b32" => mask_up(g(1)) | mask_up(g(2)),
        "v_bcnt_u32_b32" => sat(32 + y),
        "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => u32::MAX,
        _ => u32::MAX,
    }
}

fn dst64(name: &str) -> bool {
    (name.contains("_b64") || name.ends_with("_u64") || name.ends_with("_i64")) && !name.contains("_i32_") && !name.starts_with("s_cmp")
}

fn fold2(name: &str, a: u32, b: u32) -> Option<u32> {
    Some(match name {
        "s_add_u32" | "s_add_i32" => a.wrapping_add(b),
        "s_sub_u32" | "s_sub_i32" => a.wrapping_sub(b),
        "s_and_b32" => a & b,
        "s_or_b32" => a | b,
        "s_xor_b32" => a ^ b,
        "s_andn2_b32" => a & !b,
        "s_orn2_b32" => a | !b,
        "s_nand_b32" => !(a & b),
        "s_nor_b32" => !(a | b),
        "s_lshl_b32" => a << (b & 31),
        "s_lshr_b32" => a >> (b & 31),
        "s_ashr_i32" => ((a as i32) >> (b & 31)) as u32,
        "s_mul_i32" => a.wrapping_mul(b),
        "s_min_u32" => a.min(b),
        "s_max_u32" => a.max(b),
        "s_min_i32" => (a as i32).min(b as i32) as u32,
        "s_max_i32" => (a as i32).max(b as i32) as u32,
        "s_lshl1_add_u32" => (a << 1).wrapping_add(b),
        "s_lshl2_add_u32" => (a << 2).wrapping_add(b),
        "s_lshl3_add_u32" => (a << 3).wrapping_add(b),
        "s_lshl4_add_u32" => (a << 4).wrapping_add(b),
        "s_bfm_b32" => (((1u64 << (a & 31)) - 1) << (b & 31)) as u32,
        "s_bfe_u32" => {
            let (off, w) = (b & 31, b >> 16 & 0x7f);
            if w == 0 { 0 } else if w >= 32 { a >> off } else { (a >> off) & ((1 << w) - 1) }
        }
        _ => return None,
    })
}

/// Number of source operands of a VOP3 encoding (unused source fields are 0, which would read
/// as s0).
fn vop3_nsrc(inst: &Inst) -> usize {
    let name = inst.name();
    match inst.op {
        0..=0xff => 2,
        0x100..=0x13f => {
            if matches!(name, "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32") { 3 } else { 2 }
        }
        0x140..=0x17f => {
            if name.starts_with("v_mul_") { 2 } else { 3 }
        }
        0x180..=0x1ff => 1,
        _ => {
            if matches!(
                name,
                "v_xad_u32" | "v_lshl_add_u32" | "v_add_lshl_u32" | "v_fma_f16" | "v_max3_f16" | "v_add3_u32" | "v_lshl_or_b32" | "v_and_or_b32" | "v_or3_b32" | "v_permlanex16_b32"
            ) {
                3
            } else {
                2
            }
        }
    }
}

/// Scalar register(s) a vector instruction writes: (first register, is a mask).
fn valu_sdst(inst: &Inst) -> Option<(usize, bool)> {
    let name = inst.name();
    if name.starts_with("v_cmpx") {
        return Some((EXEC, true));
    }
    if name.starts_with("v_cmp") {
        return Some(match (inst.format, inst.ext) {
            (Format::Vop3, _) => (inst.get("vdst") as usize, true),
            (_, Ext::Sdwa(_)) if inst.ext_get("sd") == 1 => (inst.ext_get("sdst") as usize, true),
            _ => (VCC, true),
        });
    }
    if matches!(name, "v_readfirstlane_b32" | "v_readlane_b32") {
        return Some((inst.get("vdst") as usize, false));
    }
    let carry = matches!(
        name,
        "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" | "v_mad_u64_u32" | "v_mad_i64_i32"
    );
    if carry {
        return Some(if inst.format == Format::Vop3 { ((inst.w[0] >> 8 & 0x7f) as usize, true) } else { (VCC, true) });
    }
    None
}

impl<'a> Prog<'a> {
    fn sflags(&self, v: SVal) -> u16 {
        match v {
            Const(_) => 0,
            Val(a, _) => self.aflags(a),
            Idx(a, f) => self.aflags(a) | f | F_CALC,
            Der(a) => self.aflags(a) | F_CALC,
            Top(f) => f,
        }
    }

    fn aflags(&self, a: Atom) -> u16 {
        match a {
            Atom::Entry(n) => if n < self.ud { F_UD } else { F_ENTRY },
            Atom::VEntry(_) => F_TID,
            Atom::Mem(..) => F_TABLE,
            Atom::Buf(..) => F_SBUF,
            Atom::MemX(..) => F_TABLE | F_DYN,
            Atom::BufX(..) => F_SBUF | F_DYN,
            Atom::Sum(i) | Atom::SumHi(i) => {
                let (x, y) = self.sums[i as usize];
                self.aflags(x) | self.aflags(y) | F_CALC
            }
            Atom::And(i) => self.aflags(self.ands[i as usize].0),
            Atom::Pc(_) | Atom::PcHi(_) => F_CODE,
        }
    }

    fn vflags(&self, v: VVal) -> u16 {
        v.flags
            | match v.base {
                VBase::None => 0,
                VBase::S(a) => self.aflags(a),
                VBase::Load(site, _) => self.site_flag(site as usize),
            }
    }

    fn site_flag(&self, site: usize) -> u16 {
        let i = &self.insts[site].1;
        match i.format {
            Format::Mubuf | Format::Mtbuf => F_VBUF,
            Format::Mimg => F_IMG,
            Format::Ds => F_LDS,
            Format::Flat => if i.get("seg") == 1 { F_SCRATCH } else { F_GLOBAL },
            _ => F_CALC,
        }
    }

    fn sjoin(&self, a: SVal, b: SVal) -> SVal {
        match (a, b) {
            _ if a == b => a,
            (Idx(x, f), Idx(y, g)) if x == y => Idx(x, f | g),
            _ => Top(self.sflags(a) | self.sflags(b) | F_JOIN),
        }
    }

    /// Upper bound of a vector value as an unsigned number.
    fn vbound(&self, v: VVal) -> u32 {
        match v.base {
            VBase::None => v.add,
            VBase::Load(site, _) if v.add == 0 && v.flags == 0 => match self.insts[site as usize].1.name() {
                "buffer_load_ubyte" => 0xff,
                "buffer_load_ushort" => 0xffff,
                _ => u32::MAX,
            },
            _ => u32::MAX,
        }
    }

    /// Join; bounds that differ widen to the next 2^k - 1 so that loops settle.
    fn vjoin(&self, a: VVal, b: VVal) -> VVal {
        if a == b {
            a
        } else if a.base == b.base {
            let f = a.flags | b.flags;
            if a.add == b.add {
                VVal { base: a.base, add: a.add, flags: f }
            } else {
                VVal { base: a.base, add: mask_up(a.add.max(b.add)), flags: f | F_JOIN }
            }
        } else {
            VVal { base: VBase::None, add: mask_up(self.vbound(a).max(self.vbound(b))), flags: self.vflags(a) | self.vflags(b) | F_JOIN }
        }
    }

    /// Joins `from` into `into`; true when `into` changed.
    fn join_state(&self, into: &mut State, from: &State) -> bool {
        let mut changed = false;
        for (d, s) in into.s.iter_mut().zip(&from.s) {
            let j = self.sjoin(*d, *s);
            changed |= j != *d;
            *d = j;
        }
        for (d, s) in into.v.iter_mut().zip(&from.v) {
            let j = self.vjoin(*d, *s);
            changed |= j != *d;
            *d = j;
        }
        let keys: Vec<u16> = into.lanes.keys().copied().collect();
        for k in keys {
            match from.lanes.get(&k) {
                Some(s) => {
                    let d = into.lanes.get_mut(&k).unwrap();
                    let j = self.sjoin(*d, *s);
                    changed |= j != *d;
                    *d = j;
                }
                None => {
                    into.lanes.remove(&k);
                    changed = true;
                }
            }
        }
        changed
    }

    /// The tracked sum whose operands' high dwords are x and y.
    fn sum_hi(&self, x: Atom, y: Atom) -> Option<Atom> {
        self.sums.iter().position(|&(a, b)| self.hi_of(a) == Some(x) && self.hi_of(b) == Some(y)).map(|i| Atom::SumHi(i as u16))
    }

    fn node(&mut self, a: Atom) -> u16 {
        if let Some(&n) = self.node_ix.get(&a) {
            return n;
        }
        self.nodes.push(Node { atom: Some(a), ..Default::default() });
        self.node_ix.insert(a, self.nodes.len() as u16 - 1);
        self.nodes.len() as u16 - 1
    }

    fn desc(&mut self, a: Atom, class: u8, sub: u32) -> u16 {
        if let Some(&n) = self.desc_ix.get(&(a, class, sub)) {
            return n;
        }
        self.descs.push(Desc { atom: Some(a), class, ..Default::default() });
        self.desc_ix.insert((a, class, sub), self.descs.len() as u16 - 1);
        self.descs.len() as u16 - 1
    }

    /// Scalar operand code (8 or 9 bits, below 256) to a value.
    fn scode(&mut self, st: &State, inst: &Inst, code: u32, consume: bool) -> SVal {
        match code {
            125 => Const(0),
            0..=127 => {
                let v = st.s[code as usize];
                if consume {
                    self.note_read(v);
                }
                v
            }
            128..=192 => Const(code - 128),
            193..=208 => Const((192i32 - code as i32) as u32),
            240 => Const(0.5f32.to_bits()),
            241 => Const((-0.5f32).to_bits()),
            242 => Const(1.0f32.to_bits()),
            243 => Const((-1.0f32).to_bits()),
            244 => Const(2.0f32.to_bits()),
            245 => Const((-2.0f32).to_bits()),
            246 => Const(4.0f32.to_bits()),
            247 => Const((-4.0f32).to_bits()),
            248 => Const(0x3e22f983),
            255 => Const(inst.literal.unwrap_or(0)),
            _ => {
                if self.recording {
                    *self.rec.special_src.entry(code).or_default() += 1;
                }
                Top(F_MASK)
            }
        }
    }

    /// A use of a register's value other than a copy, as a pointer or as a descriptor word.
    fn note_read(&mut self, v: SVal) {
        if !self.recording {
            return;
        }
        if let Val(Atom::Entry(n), _) | Idx(Atom::Entry(n), _) = v {
            *self.rec.entry_roles.entry(n).or_default() |= 4;
            if n as usize == M0 {
                self.rec.m0_entry_read = true;
            }
        }
    }

    fn note_role(&mut self, v: SVal, role: u8) {
        if !self.recording {
            return;
        }
        let root = match v {
            Val(Atom::And(i), _) | Idx(Atom::And(i), _) => self.ands[i as usize].0,
            Val(a, _) | Idx(a, _) => a,
            _ => return,
        };
        if let Atom::Entry(n) = root {
            *self.rec.entry_roles.entry(n).or_default() |= role;
        }
    }

    fn set_s(&mut self, st: &mut State, reg: usize, v: SVal) {
        if reg == NULL || reg >= 128 {
            return;
        }
        if reg == M0 && self.recording {
            let what = match v {
                Const(c) => format!("constant {c:#x}"),
                Val(Atom::Entry(124), 0) => "its entry value (restore)".to_string(),
                other => format!("{}", flag_names(self.sflags(other))),
            };
            *self.rec.m0_writes.entry(what).or_default() += 1;
        }
        st.s[reg] = v;
    }

    /// (low, high) of a 64-bit scalar operand.
    fn spair(&mut self, st: &State, inst: &Inst, code: u32, consume: bool) -> (SVal, SVal) {
        let lo = self.scode(st, inst, code, consume);
        let hi = match code {
            125 => Const(0),
            0..=126 => st.s[code as usize + 1],
            128..=192 => Const(0),
            193..=208 => Const(u32::MAX),
            255 => Const(0),
            _ => Top(F_MASK),
        };
        (lo, hi)
    }

    fn and(&mut self, a: Atom, mask: u32) -> Atom {
        let i = self.ands.iter().position(|&x| x == (a, mask)).unwrap_or_else(|| {
            self.ands.push((a, mask));
            self.ands.len() - 1
        });
        Atom::And(i as u16)
    }

    /// The dword that holds the high half when `a` is the low half of a 64-bit value.
    fn hi_of(&self, a: Atom) -> Option<Atom> {
        match a {
            Atom::And(i) => self.ands[i as usize].0.next(),
            _ => a.next(),
        }
    }

    fn sum(&mut self, a: Atom, b: Atom) -> Atom {
        if let Some(&i) = self.sum_ix.get(&(a, b)) {
            return Atom::Sum(i);
        }
        self.sums.push((a, b));
        self.sum_ix.insert((a, b), self.sums.len() as u16 - 1);
        Atom::Sum(self.sums.len() as u16 - 1)
    }

    fn add(&mut self, a: SVal, b: SVal) -> SVal {
        match (a, b) {
            // Low dword of pointer + 64-bit value (a table-relative offset stored in a table).
            (Val(x, c), Val(y, d)) if self.hi_of(x).is_some() && self.hi_of(y).is_some() => Val(self.sum(x, y), c.wrapping_add(d)),
            (Const(x), Const(y)) => Const(x.wrapping_add(y)),
            (Val(at, c), Const(y)) | (Const(y), Val(at, c)) => Val(at, c.wrapping_add(y)),
            (Idx(at, f), Const(_)) | (Const(_), Idx(at, f)) => Idx(at, f),
            (Val(at, _), o @ Top(_)) | (o @ Top(_), Val(at, _)) => Idx(at, self.sflags(o)),
            (Idx(at, f), o @ Top(_)) | (o @ Top(_), Idx(at, f)) => Idx(at, f | self.sflags(o)),
            _ => Top(self.sflags(a) | self.sflags(b) | F_CALC),
        }
    }

    /// Resolves a pointer held in two registers to (table, constant byte offset).
    fn pointer(&mut self, lo: SVal, hi: SVal) -> Result<(u16, u32), (String, String)> {
        match (lo, hi) {
            (Val(a, add), Val(h, _)) if self.hi_of(a) == Some(h) => {
                self.note_role(lo, 1);
                self.note_role(hi, 1);
                Ok((self.node(a), add))
            }
            (Idx(a, f), Val(h, _) | Idx(h, _)) if self.hi_of(a) == Some(h) => {
                self.note_role(lo, 1);
                self.note_role(hi, 1);
                let t = self.node(a);
                Err(("base = table pointer + computed offset".into(), format!("pointer {} + {{{}}}", self.node_name(t), flag_names(f))))
            }
            _ => {
                let f = self.sflags(lo) | self.sflags(hi);
                let cat = if f & (F_CALC | F_JOIN | F_MASK | F_LANE | F_DYN) != 0 { format!("base computed {}", index_class(f)) } else { "base is not a pointer pair".to_string() };
                Err((cat, format!("lo {} hi {}", self.sval_str(lo), self.sval_str(hi))))
            }
        }
    }

    /// Resolves `n` consecutive descriptor registers starting at `reg` to a descriptor.
    /// Ok(None) when every word is a constant in the code (an immediate sampler, the all-of-memory
    /// resource of the ray intersection instructions).
    fn descriptor(&mut self, st: &State, reg: usize, n: usize, class: u8) -> Result<Option<u16>, String> {
        let first = st.s[reg];
        if (0..n).all(|k| matches!(st.s.get(reg + k), Some(Const(_)))) {
            return Ok(None);
        }
        if let Val(a, 0) = first {
            let mut cur = a;
            let mut ok = true;
            for k in 1..n {
                match (cur.next(), st.s.get(reg + k)) {
                    (Some(nx), Some(&Val(b, 0))) if nx == b => cur = nx,
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                for k in 0..n {
                    self.note_role(st.s[reg + k], 2);
                }
                return Ok(Some(self.desc(a, class, 0)));
            }
        }
        // A 4-dword descriptor assembled in registers around a pointer: {pointer lo, pointer hi
        // (with stride bits), size, flags}. The pointer may carry an offset or be rescaled.
        if class == 0 || class == 3 {
            let (a, off) = match first {
                Val(a, add) => (Some(a), Built::Plus(add)),
                Idx(a, f) => (Some(a), Built::Computed(f)),
                Der(a) => (Some(a), Built::Derived),
                _ => (None, Built::Derived),
            };
            let h = match st.s[reg + 1] {
                Val(h, _) | Idx(h, _) | Der(h) => Some(h),
                _ => None,
            };
            if let (Some(a), Some(h)) = (a, h) {
                if self.hi_of(a) == Some(h) {
                    self.note_role(first, 1);
                    self.note_role(st.s[reg + 1], 1);
                    // One descriptor per distinct base: a pointer serves several built descriptors.
                    let d = match off {
                        Built::Plus(add) => self.desc(a, 4, add),
                        Built::Computed(_) => self.desc(a, 5, 0),
                        Built::Derived => self.desc(a, 6, 0),
                    };
                    let size = st.s[reg + 2];
                    let e = &mut self.descs[d as usize];
                    e.built = match (e.built, off) {
                        (Some((Built::Computed(f), _)), Built::Computed(g)) => Some((Built::Computed(f | g), size)),
                        _ => Some((off, size)),
                    };
                    return Ok(Some(d));
                }
            }
        }
        let words: Vec<String> = (0..n.min(4)).map(|k| self.sval_str(st.s[(reg + k).min(127)])).collect();
        Err(words.join(", "))
    }

    fn nonstatic(&mut self, idx: usize, cat: &str, detail: String) {
        if self.recording {
            self.rec.nonstatic.push((idx, cat.to_string(), detail));
        }
    }

    fn site(&mut self, idx: usize, what: String) {
        if self.recording {
            self.rec.sites.push((idx, what));
        }
    }

    fn count(&mut self, key: &'static str) {
        if self.recording {
            *self.rec.counts.entry(key).or_default() += 1;
        }
    }

    fn atom_str(&self, a: Atom) -> String {
        match a {
            Atom::Entry(n) if n < self.ud => format!("ud[{n}]"),
            Atom::Entry(n) => format!("s{n}@entry"),
            Atom::VEntry(n) => format!("v{n}@entry"),
            Atom::Mem(t, o) => format!("T{t}+{o:#x}"),
            Atom::Buf(d, o) => format!("D{d}:{o:#x}"),
            Atom::And(i) => format!("and{i}"),
            Atom::Sum(i) => format!("sum{i}"),
            Atom::SumHi(i) => format!("sum{i}(hi)"),
            Atom::MemX(t, s, k) => format!("T{t}[reg@{:#x}]+{:#x}", self.insts[s as usize].0 * 4, k * 4),
            Atom::BufX(d, s, k) => format!("D{d}:[reg@{:#x}]+{:#x}", self.insts[s as usize].0 * 4, k * 4),
            Atom::Pc(x) => format!("code+{:#x}", x * 4),
            Atom::PcHi(x) => format!("code+{:#x}(hi)", x * 4),
        }
    }

    fn sval_str(&self, v: SVal) -> String {
        match v {
            Const(c) => format!("{c:#x}"),
            Val(a, 0) => self.atom_str(a),
            Val(a, c) => format!("{}+{c:#x}", self.atom_str(a)),
            Idx(a, f) => format!("{}+{{{}}}", self.atom_str(a), flag_names(f)),
            Der(a) => format!("bits({})", self.atom_str(a)),
            Top(f) => format!("{{{}}}", flag_names(f)),
        }
    }

    fn vval_str(&self, v: VVal) -> String {
        let b = match v.base {
            VBase::None => String::new(),
            VBase::S(a) => self.atom_str(a),
            VBase::Load(site, k) => {
                let (off, inst) = &self.insts[site as usize];
                let d = match self.rec.site_desc.get(&(site as usize)) {
                    Some(d) => format!(" of D{d}"),
                    None => String::new(),
                };
                format!("{}@{:#x}{d}.{k}", inst.name(), off * 4)
            }
        };
        match (v.base, v.flags) {
            (VBase::None, 0) => format!("{:#x}", v.add),
            (VBase::None, f) => format!("{{{}}}", flag_names(f)),
            (_, 0) if v.add == 0 => b,
            (_, 0) => format!("{b}+{:#x}", v.add),
            (_, f) => format!("{b}+{{{}}}", flag_names(f)),
        }
    }

    /// Name of a table by its pointer chain from the dispatch registers.
    fn node_name(&self, t: u16) -> String {
        self.ptr_name(self.nodes[t as usize].atom.unwrap())
    }

    /// Name of the 64-bit value whose low dword is `a`.
    fn ptr_name(&self, a: Atom) -> String {
        match a {
            Atom::Entry(n) if n < self.ud => format!("ud[{}:{}]", n, n + 1),
            Atom::Entry(n) => format!("s[{}:{}]@entry", n, n + 1),
            Atom::Pc(x) => format!("pc(code+{:#x})", x * 4),
            Atom::Sum(i) => {
                let (x, y) = self.sums[i as usize];
                format!("({}) + ({})", self.ptr_name(x), self.ptr_name(y))
            }
            Atom::And(i) => format!("({} & ~{:#x})", self.ptr_name(self.ands[i as usize].0), !self.ands[i as usize].1),
            a => self.slot_name(a),
        }
    }

    fn desc_name(&self, d: u16) -> String {
        let n = [4, 8, 4, 4, 2, 2, 2][self.descs[d as usize].class as usize];
        if let Some((how, size)) = self.descs[d as usize].built {
            let ptr = self.ptr_name(self.descs[d as usize].atom.unwrap());
            let how = match how {
                Built::Plus(add) => format!("pointer {ptr} +{add:#x}"),
                Built::Computed(f) => format!("pointer {ptr} + offset computed from {{{}}}", flag_names(f)),
                Built::Derived => format!("a bit range of pointer {ptr}"),
            };
            return format!("built in registers: base = {how}, size word {}", self.sval_str(size));
        }
        match self.descs[d as usize].atom.unwrap() {
            Atom::Entry(r) if r < self.ud => format!("ud[{}:{}]", r, r as usize + n - 1),
            Atom::Entry(r) => format!("s[{}:{}]@entry", r, r as usize + n - 1),
            a => self.slot_name(a),
        }
    }

    /// Name of the memory slot an atom is loaded from, as a chain from the dispatch registers.
    fn slot_name(&self, a: Atom) -> String {
        match a {
            Atom::Mem(p, o) => format!("{} -> +{o:#x}", self.node_name(p)),
            Atom::Buf(d, o) => format!("{} => buffer+{o:#x}", self.desc_name(d)),
            Atom::MemX(p, s, k) => format!("{} -> +[register @{:#x}]+{:#x}", self.node_name(p), self.insts[s as usize].0 * 4, k * 4),
            Atom::BufX(d, s, k) => format!("{} => buffer+[register @{:#x}]+{:#x}", self.desc_name(d), self.insts[s as usize].0 * 4, k * 4),
            a => self.atom_str(a),
        }
    }

    /// True when the descriptor's location (or, built in registers, its base) follows from the
    /// dispatch registers by constant offsets alone.
    fn desc_static(&self, d: u16) -> bool {
        let e = &self.descs[d as usize];
        self.atom_static(e.atom.unwrap()) && !matches!(e.built, Some((Built::Computed(_), _)))
    }

    /// Origins of every register offset on the way from the dispatch registers to a slot.
    fn chain_flags(&self, a: Atom) -> u16 {
        let site = |s: u32| self.rec.site_index.get(&(s as usize)).copied().unwrap_or(0);
        match a {
            Atom::Mem(p, _) => self.chain_flags(self.nodes[p as usize].atom.unwrap()),
            Atom::MemX(p, s, _) => site(s) | self.chain_flags(self.nodes[p as usize].atom.unwrap()),
            Atom::Buf(d, _) => self.desc_chain_flags(d),
            Atom::BufX(d, s, _) => site(s) | self.desc_chain_flags(d),
            Atom::Sum(i) | Atom::SumHi(i) => self.chain_flags(self.sums[i as usize].0) | self.chain_flags(self.sums[i as usize].1),
            Atom::And(i) => self.chain_flags(self.ands[i as usize].0),
            _ => 0,
        }
    }

    fn desc_chain_flags(&self, d: u16) -> u16 {
        let e = &self.descs[d as usize];
        self.chain_flags(e.atom.unwrap()) | if let Some((Built::Computed(f), _)) = e.built { f } else { 0 }
    }

    /// True when the slot is at a constant offset on every hop from the dispatch registers.
    fn atom_static(&self, a: Atom) -> bool {
        match a {
            Atom::Mem(p, _) => self.atom_static(self.nodes[p as usize].atom.unwrap()),
            Atom::Buf(d, _) => self.desc_static(d),
            Atom::MemX(..) | Atom::BufX(..) => false,
            Atom::Sum(i) | Atom::SumHi(i) => self.atom_static(self.sums[i as usize].0) && self.atom_static(self.sums[i as usize].1),
            Atom::And(i) => self.atom_static(self.ands[i as usize].0),
            _ => true,
        }
    }

    /// Pointer hops from the dispatch registers to a table.
    fn node_depth(&self, t: u16) -> usize {
        self.ptr_depth(self.nodes[t as usize].atom.unwrap())
    }

    fn ptr_depth(&self, a: Atom) -> usize {
        match a {
            Atom::Mem(p, _) | Atom::MemX(p, ..) => 1 + self.node_depth(p),
            Atom::Buf(d, _) | Atom::BufX(d, ..) => 2 + self.desc_depth(d),
            Atom::Sum(i) => self.ptr_depth(self.sums[i as usize].0).max(self.ptr_depth(self.sums[i as usize].1)),
            Atom::And(i) => self.ptr_depth(self.ands[i as usize].0),
            _ => 1,
        }
    }

    /// Pointer hops from the dispatch registers to the table holding a descriptor (0 = in user data).
    fn desc_depth(&self, d: u16) -> usize {
        match self.descs[d as usize].atom.unwrap() {
            Atom::Mem(p, _) | Atom::MemX(p, ..) => self.node_depth(p),
            Atom::Buf(b, _) | Atom::BufX(b, ..) => 1 + self.desc_depth(b),
            _ => 0,
        }
    }

    /// Where a vector value comes from, for the summary.
    fn origin(&self, v: VVal) -> String {
        match v.base {
            VBase::Load(site, _) => {
                let i = &self.insts[site as usize].1;
                match i.format {
                    Format::Mubuf | Format::Mtbuf => match self.rec.site_desc.get(&(site as usize)) {
                        Some(&d) if self.desc_static(d) => "read from a buffer with a static descriptor".into(),
                        Some(_) => "read from a buffer whose descriptor sits in a register-indexed slot".into(),
                        None => "read from a buffer with an unresolved descriptor".into(),
                    },
                    Format::Flat if i.get("seg") == 2 => "read by an earlier global_load".into(),
                    Format::Flat => "read from scratch".into(),
                    Format::Ds => "read from LDS".into(),
                    _ => "an image result".into(),
                }
            }
            VBase::S(a) => match a {
                Atom::Mem(..) | Atom::MemX(..) => "a table dword (s_load)".into(),
                Atom::Buf(..) | Atom::BufX(..) => "an s_buffer_load dword".into(),
                Atom::Entry(_) => "a dispatch register".into(),
                Atom::VEntry(_) => "a thread id register".into(),
                _ => "the program counter".into(),
            },
            VBase::None if v.flags == 0 => "a constant".into(),
            VBase::None => format!("mixed from {{{}}}", flag_names(v.flags & !(F_CALC | F_JOIN | F_MASK))),
        }
    }

    fn s2v(&self, v: SVal) -> VVal {
        match v {
            Const(c) => vconst(c),
            Val(a, add) => VVal { base: VBase::S(a), add, flags: 0 },
            Idx(a, f) => VVal { base: VBase::S(a), add: u32::MAX, flags: f | F_CALC },
            Der(a) => vtop(self.aflags(a) | F_CALC),
            Top(f) => vtop(f),
        }
    }

    /// Source operand (9-bit code, 256+ = vector register) as a vector value.
    fn vsrc(&mut self, st: &State, inst: &Inst, code: u32) -> VVal {
        if code >= 256 {
            let v = st.v[(code - 256) as usize];
            if let (true, VBase::S(Atom::VEntry(n))) = (self.recording, v.base) {
                self.rec.ventry.insert(n);
            }
            v
        } else {
            let s = self.scode(st, inst, code, true);
            self.s2v(s)
        }
    }

    fn set_v(&mut self, st: &mut State, reg: usize, v: VVal) {
        if reg < st.v.len() {
            st.v[reg] = v;
        }
        // A vector write may change any lane: spill slots in this register are gone.
        let (lo, hi) = ((reg as u16) << 8, (reg as u16) << 8 | 0xff);
        if st.lanes.range(lo..=hi).next().is_some() {
            let keys: Vec<u16> = st.lanes.range(lo..=hi).map(|(k, _)| *k).collect();
            for k in keys {
                st.lanes.remove(&k);
            }
        }
    }

    fn step(&mut self, st: &mut State, idx: usize) {
        let insts = self.insts;
        let (off, inst) = &insts[idx];
        let name = inst.name();
        let masks = if self.wave64 { 2 } else { 1 };
        match inst.format {
            Format::Sop2 => {
                let d = inst.get("sdst") as usize;
                let (c0, c1) = (inst.get("ssrc0"), inst.get("ssrc1"));
                let copy = matches!(name, "s_cselect_b32" | "s_cselect_b64");
                if dst64(name) {
                    let (a, ah) = self.spair(st, inst, c0, !copy);
                    let (b, bh) = if matches!(name, "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" | "s_bfe_u64" | "s_bfm_b64") {
                        (self.scode(st, inst, c1, true), Const(0))
                    } else {
                        self.spair(st, inst, c1, !copy)
                    };
                    let (lo, hi) = match (name, b) {
                        ("s_cselect_b64", _) => (self.sjoin(a, b), self.sjoin(ah, bh)),
                        ("s_bfm_b64", Const(y)) if matches!(a, Const(_)) => {
                            let Const(x) = a else { unreachable!() };
                            let m = (((1u128 << (x & 63)) - 1) << (y & 63)) as u64;
                            (Const(m as u32), Const((m >> 32) as u32))
                        }
                        // Bits [47:0] of a pointer: the low dword and the pointer's identity survive.
                        ("s_bfe_u64", Const(k)) if k & 0x3f == 0 && k >> 16 & 0x7f >= 32 => (a, ah),
                        // Another bit range of a pointer (a base address in coarser units).
                        ("s_bfe_u64", Const(_)) if matches!((a, ah), (Val(x, 0), Val(y, _)) if x.next() == Some(y)) => {
                            let (Val(x, _), Val(y, _)) = (a, ah) else { unreachable!() };
                            (Der(x), Der(y))
                        }
                        _ => {
                            let f = self.sflags(a) | self.sflags(ah) | self.sflags(b) | self.sflags(bh) | F_CALC;
                            (Top(f), Top(f))
                        }
                    };
                    self.set_s(st, d, lo);
                    self.set_s(st, d + 1, hi);
                } else {
                    let a = self.scode(st, inst, c0, !copy);
                    let b = self.scode(st, inst, c1, !copy);
                    let r = match (name, a, b) {
                        ("s_cselect_b32", ..) => self.sjoin(a, b),
                        (_, Const(x), Const(y)) if fold2(name, x, y).is_some() => Const(fold2(name, x, y).unwrap()),
                        ("s_add_u32" | "s_add_i32", ..) => self.add(a, b),
                        ("s_sub_u32" | "s_sub_i32", Val(at, c), Const(y)) => Val(at, c.wrapping_sub(y)),
                        // High half of a 64-bit add of a constant: the pointer keeps its identity.
                        ("s_addc_u32", x, Const(0)) | ("s_addc_u32", Const(0), x) => x,
                        ("s_addc_u32", Val(x, _), Val(y, _)) if self.sum_hi(x, y).is_some() => Val(self.sum_hi(x, y).unwrap(), 0),
                        // Constant changes to the upper bits of a dword (stride bits or-ed into the high
                        // half of a pointer, truncation to 48 bits) keep the dword's identity.
                        ("s_or_b32", Val(at, c), Const(k)) | ("s_or_b32", Const(k), Val(at, c)) => Val(at, c | k),
                        ("s_pack_ll_b32_b16", Val(at, c), Const(0)) => Val(at, c),
                        ("s_and_b32", Val(at, c), Const(0xffff)) | ("s_and_b32", Const(0xffff), Val(at, c)) => Val(at, c),
                        // Tag bits cleared from the low dword of a pointer.
                        ("s_and_b32", Val(at, 0), Const(k)) | ("s_and_b32", Const(k), Val(at, 0)) if !k < 16 && at.next().is_some() => Val(self.and(at, k), 0),
                        ("s_addc_u32", Val(at, _) | Idx(at, _), o) | ("s_addc_u32", o, Val(at, _) | Idx(at, _)) => Idx(at, self.sflags(o)),
                        ("s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32", Const(x), _) => {
                            let sh = (name.as_bytes()[6] - b'0') as u32;
                            self.add(Const(x << sh), b)
                        }
                        ("s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32", _, Val(at, _) | Idx(at, _)) => Idx(at, self.sflags(a)),
                        ("s_and_b32", x, Const(u32::MAX)) | ("s_and_b32", Const(u32::MAX), x) => x,
                        ("s_or_b32" | "s_xor_b32", x, Const(0)) | ("s_or_b32" | "s_xor_b32", Const(0), x) => x,
                        ("s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32", x, Const(0)) => x,
                        _ => Top(self.sflags(a) | self.sflags(b) | F_CALC),
                    };
                    self.set_s(st, d, r);
                }
            }
            Format::Sopk => {
                let d = inst.get("sdst") as usize;
                let k = inst.get("simm16") as u16 as i16 as i32 as u32;
                match name {
                    "s_movk_i32" => self.set_s(st, d, Const(k)),
                    "s_addk_i32" => {
                        let a = st.s[d];
                        let r = self.add(a, Const(k));
                        self.set_s(st, d, r);
                    }
                    "s_mulk_i32" => {
                        let r = match st.s[d] {
                            Const(x) => Const(x.wrapping_mul(k)),
                            o => Top(self.sflags(o) | F_CALC),
                        };
                        self.set_s(st, d, r);
                    }
                    "s_setreg_b32" => {
                        if self.recording {
                            let v = self.sval_str(st.s[d]);
                            let id = inst.get("simm16") & 0x3f;
                            let reg = match id {
                                20 => "FLAT_SCR_LO".to_string(),
                                21 => "FLAT_SCR_HI".to_string(),
                                _ => format!("{id}"),
                            };
                            self.rec.setreg.push(format!("@{:#x} s_setreg_b32 hwreg {reg} <- s{d} = {v}", off * 4));
                            *self.rec.counts.entry("s_setreg_b32 sites").or_default() += 1;
                        }
                        let v = st.s[d];
                        self.note_read(v);
                    }
                    _ if name.starts_with("s_cmpk") || name.starts_with("s_waitcnt") => {
                        if name.starts_with("s_cmpk") {
                            let v = st.s[d];
                            self.note_read(v);
                        }
                    }
                    _ => self.set_s(st, d, Top(F_CALC)),
                }
            }
            Format::Sop1 => {
                let d = inst.get("sdst") as usize;
                let c0 = inst.get("ssrc0");
                match name {
                    "s_mov_b32" => {
                        let a = self.scode(st, inst, c0, false);
                        self.set_s(st, d, a);
                    }
                    "s_mov_b64" => {
                        let (a, ah) = self.spair(st, inst, c0, false);
                        self.set_s(st, d, a);
                        self.set_s(st, d + 1, ah);
                    }
                    "s_getpc_b64" => {
                        let next = (*off + inst.len_dwords()) as u32;
                        self.set_s(st, d, Val(Atom::Pc(next), 0));
                        self.set_s(st, d + 1, Val(Atom::PcHi(next), 0));
                    }
                    _ if name.contains("saveexec") => {
                        let n = if name.ends_with("b64") { 2 } else { 1 };
                        for k in 0..n {
                            self.set_s(st, d + k, Top(F_MASK));
                            self.set_s(st, EXEC + k, Top(F_MASK));
                        }
                    }
                    _ => {
                        let (a, ah) = self.spair(st, inst, c0, true);
                        let f = self.sflags(a) | if name.ends_with("b64") || name.ends_with("i64") { self.sflags(ah) } else { 0 } | F_CALC;
                        let r = match (name, a) {
                            ("s_bitset1_b32", Const(bit)) => match st.s[d] {
                                Const(x) => Const(x | 1 << (bit & 31)),
                                Val(at, c) => Val(at, c | 1 << (bit & 31)),
                                o => Top(self.sflags(o) | F_CALC),
                            },
                            ("s_bitset0_b32", Const(bit)) => match st.s[d] {
                                Const(x) => Const(x & !(1 << (bit & 31))),
                                o => Top(self.sflags(o) | F_CALC),
                            },
                            ("s_not_b32", Const(x)) => Const(!x),
                            ("s_brev_b32", Const(x)) => Const(x.reverse_bits()),
                            _ => Top(f),
                        };
                        self.set_s(st, d, r);
                        if dst64(name) {
                            self.set_s(st, d + 1, Top(f));
                        }
                    }
                }
            }
            Format::Sopc => {
                for f in ["ssrc0", "ssrc1"] {
                    self.scode(st, inst, inst.get(f), true);
                }
            }
            Format::Sopp => {}
            Format::Smem => self.smem(st, idx),
            Format::Vop1 | Format::Vop2 | Format::Vopc | Format::Vop3 | Format::Vop3p => self.valu(st, idx, masks),
            Format::Mubuf | Format::Mtbuf => {
                let reg = inst.get("srsrc") as usize * 4;
                let d = self.descriptor(st, reg, 4, 0);
                let (offen, idxen) = (inst.get("offen"), inst.get("idxen"));
                let va = inst.get("vaddr") as usize;
                let mut xf = 0;
                for k in 0..(offen + idxen) as usize {
                    let v = st.v[va + k];
                    if let (true, VBase::S(Atom::VEntry(n))) = (self.recording, v.base) {
                        self.rec.ventry.insert(n);
                    }
                    xf |= self.vflags(v);
                }
                let so = self.scode(st, inst, inst.get("soffset"), true);
                xf |= self.sflags(so);
                let store = name.contains("store");
                let atomic = name.contains("atomic");
                self.count(if store { "buffer store sites" } else if atomic { "buffer atomic sites" } else { "buffer load sites" });
                match d {
                    Ok(None) => self.nonstatic(idx, "buffer_* descriptor: every word a constant", String::new()),
                    Ok(Some(d)) => {
                        self.site(idx, format!("D{d}"));
                        let st_chain = self.desc_static(d);
                        self.count(if st_chain { "buffer_* / tbuffer_* sites, static descriptor" } else { "buffer_* / tbuffer_* sites, descriptor in a register-indexed slot" });
                        if self.recording {
                            let e = &mut self.descs[d as usize];
                            e.used = true;
                            *e.uses.entry(name).or_default() += 1;
                            e.index_flags |= xf;
                            e.max_imm = e.max_imm.max(inst.get("offset"));
                            e.writes |= store || atomic;
                            e.reads |= !store;
                            self.rec.site_desc.insert(idx, d);
                        }
                    }
                    Err(words) => {
                        let f = (0..4).fold(0, |f, k| f | self.sflags(st.s[reg + k]));
                        let cat = self.desc_cat(f);
                        self.nonstatic(idx, &format!("{} descriptor: {cat}", if inst.format == Format::Mubuf { "buffer_*" } else { "tbuffer_*" }), words);
                    }
                }
                if !store {
                    if let Some(&(r, n)) = super::regs::vgprs(inst).last() {
                        for k in 0..n {
                            self.set_v(st, (r + k) as usize, VVal { base: VBase::Load(idx as u32, k as u8), add: 0, flags: 0 });
                        }
                    }
                }
            }
            Format::Mimg => {
                let reg = inst.get("srsrc") as usize * 4;
                let n = if inst.get("r128") == 1 { 4 } else { 8 };
                let d = self.descriptor(st, reg, n, if n == 8 { 1 } else { 3 });
                let store = name.contains("store");
                let atomic = name.contains("atomic");
                self.count(if store { "image store sites" } else if atomic { "image atomic sites" } else { "image read sites" });
                match d {
                    Ok(None) => {
                        // Base 0, all of memory: the address is entirely in the vector operands.
                        self.count("image_* sites, resource words all constant (ray intersection)");
                        if self.recording {
                            let mut a: Vec<usize> = vec![inst.get("vaddr") as usize];
                            if inst.nsa.is_empty() {
                                a.push(a[0] + 1);
                            } else {
                                a.push((inst.nsa[0] & 0xff) as usize);
                            }
                            let hi = if name.contains("bvh64") { Some(st.v[a[1]]) } else { None };
                            self.rec.flat.push(FlatSite { idx, lo: st.v[a[0]], hi, saddr: None, offset: 0 });
                        }
                    }
                    Ok(Some(d)) => {
                        self.site(idx, format!("D{d}"));
                        let st_chain = self.desc_static(d);
                        self.count(if st_chain { "image_* sites, static resource" } else { "image_* sites, resource in a register-indexed slot" });
                        if self.recording {
                            let e = &mut self.descs[d as usize];
                            e.used = true;
                            *e.uses.entry(name).or_default() += 1;
                            e.writes |= store || atomic;
                            e.reads |= !store;
                            self.rec.site_desc.insert(idx, d);
                        }
                    }
                    Err(words) => {
                        let f = (0..n).fold(0, |f, k| f | self.sflags(st.s[(reg + k).min(127)]));
                        let cat = self.desc_cat(f);
                        self.nonstatic(idx, &format!("image_* resource: {cat}"), words);
                    }
                }
                if name.contains("sample") || name.contains("gather") {
                    let sreg = inst.get("ssamp") as usize * 4;
                    match self.descriptor(st, sreg, 4, 2) {
                        Ok(None) => self.count("image_* sampler sites, sampler words constant in the code"),
                        Ok(Some(d)) => {
                            self.site(idx, format!("sampler D{d}"));
                            let st_chain = self.desc_static(d);
                            self.count(if st_chain { "image_* sampler sites, static sampler" } else { "image_* sampler sites, sampler in a register-indexed slot" });
                            if self.recording {
                                let e = &mut self.descs[d as usize];
                                e.used = true;
                                e.reads = true;
                                *e.uses.entry(name).or_default() += 1;
                            }
                        }
                        Err(words) => {
                            let f = (0..4).fold(0, |f, k| f | self.sflags(st.s[sreg + k]));
                            let cat = self.desc_cat(f);
                            self.count("image_* sampler sites, not resolved");
                    self.nonstatic(idx, &format!("image_* sampler: {cat}"), words);
                        }
                    }
                }
                if !store {
                    if let Some(&(r, n)) = super::regs::vgprs(inst).first() {
                        for k in 0..n {
                            self.set_v(st, (r + k) as usize, VVal { base: VBase::Load(idx as u32, k as u8), add: 0, flags: 0 });
                        }
                    }
                }
            }
            Format::Ds => {
                if self.recording {
                    if name.contains("addtid") {
                        let m0 = match st.s[M0] {
                            Const(0) => "constant 0".to_string(),
                            Const(c) => format!("constant {c:#x}"),
                            Val(Atom::Entry(124), 0) => "its entry value".to_string(),
                            o => format!("{{{}}}", flag_names(self.sflags(o))),
                        };
                        *self.rec.addtid_m0.entry(m0).or_default() += 1;
                        self.rec.ds_addtid += 1;
                    } else {
                        self.rec.ds_other += 1;
                    }
                }
                let returns = name.starts_with("ds_read") || name.contains("rtn") || name.starts_with("ds_bpermute");
                if returns {
                    if let Some(&(r, n)) = super::regs::vgprs(inst).last() {
                        for k in 0..n {
                            self.set_v(st, (r + k) as usize, VVal { base: VBase::Load(idx as u32, k as u8), add: 0, flags: 0 });
                        }
                    }
                }
            }
            Format::Flat => {
                let seg = inst.get("seg");
                let saddr = inst.get("saddr");
                let a = inst.get("addr") as usize;
                let sa = if saddr == 0x7d { None } else { Some((st.s[saddr as usize], st.s[(saddr as usize + 1).min(127)])) };
                let wide = seg == 0 || (seg == 2 && sa.is_none());
                self.count(match seg {
                    0 => "flat sites",
                    1 => "scratch sites",
                    _ => "global sites",
                });
                if self.recording {
                    let site = FlatSite { idx, lo: st.v[a], hi: if wide { Some(st.v[a + 1]) } else { None }, saddr: sa, offset: inst.get("offset") };
                    self.rec.flat.push(site);
                }
                if name.contains("load") {
                    let n = match name {
                        "global_load_dwordx2" => 2,
                        "global_load_dwordx3" => 3,
                        "global_load_dwordx4" => 4,
                        _ => 1,
                    };
                    let r = inst.get("vdst") as usize;
                    for k in 0..n {
                        self.set_v(st, r + k, VVal { base: VBase::Load(idx as u32, k as u8), add: 0, flags: 0 });
                    }
                }
            }
            Format::Vintrp | Format::Exp => {}
        }
    }

    fn desc_cat(&self, f: u16) -> String {
        if f & (F_CALC | F_JOIN | F_MASK | F_LANE | F_DYN) != 0 {
            format!("words computed {}", index_class(f))
        } else {
            "words are not one consecutive table slot".to_string()
        }
    }

    fn smem(&mut self, st: &mut State, idx: usize) {
        let insts = self.insts;
        let (_, inst) = &insts[idx];
        let n = 1u32 << (inst.op & 7);
        let base = inst.get("sbase") as usize * 2;
        let dst = inst.get("sdata") as usize;
        let imm = ((inst.get("offset") << 11) as i32 >> 11) as u32;
        let so = inst.get("soffset");
        let index = if so == 0x7d { Const(0) } else { self.scode(st, inst, so, true) };
        let buffer = inst.op >= 8;
        self.count(if buffer { "s_buffer_load sites" } else { "s_load sites" });
        let mut result: Vec<SVal> = Vec::new();
        if !buffer {
            let (lo, hi) = (st.s[base], st.s[base + 1]);
            match (self.pointer(lo, hi), index) {
                (Ok((t, add)), Const(x)) => {
                    let o = add.wrapping_add(imm).wrapping_add(x);
                    if self.recording {
                        let e = &mut self.nodes[t as usize];
                        e.used = true;
                        *e.loads.entry((o, n)).or_default() += 1;
                    }
                    self.site(idx, format!("T{t}+{o:#x}"));
                    let st_chain = self.atom_static(self.nodes[t as usize].atom.unwrap());
                    self.count(if st_chain { "s_load sites, static chain" } else { "s_load sites, constant offset in a table behind a register-indexed slot" });
                    result = (0..n).map(|k| Val(Atom::Mem(t, o.wrapping_add(4 * k)), 0)).collect();
                }
                (Ok((t, add)), ix) => {
                    let f = self.sflags(ix);
                    self.rec.site_index.insert(idx, f);
                    if self.recording {
                        self.nodes[t as usize].used = true;
                        self.nodes[t as usize].indexed += 1;
                        self.nodes[t as usize].index_flags |= f;
                    }
                    self.site(idx, format!("T{t}+{:#x}+register", add.wrapping_add(imm)));
                    let d = format!("table {} +{:#x} + register {}", self.node_name(t), add.wrapping_add(imm), self.sval_str(ix));
                    self.nonstatic(idx, &format!("s_load: register offset, {}", index_class(f)), d);
                    result = (0..n).map(|k| Val(Atom::MemX(t, idx as u32, k as u8), 0)).collect();
                }
                (Err((cat, d)), _) => {
                    self.site(idx, "unresolved".into());
                    self.nonstatic(idx, &format!("s_load: {cat}"), d)
                }
            }
        } else {
            match (self.descriptor(st, base, 4, 0), index) {
                (Ok(None), _) => self.nonstatic(idx, "s_buffer_load descriptor: every word a constant", String::new()),
                (Ok(Some(d)), Const(x)) => {
                    let o = imm.wrapping_add(x);
                    self.site(idx, format!("D{d}+{o:#x}"));
                    if self.recording {
                        let e = &mut self.descs[d as usize];
                        e.used = true;
                        e.reads = true;
                        *e.smem.entry((o, n)).or_default() += 1;
                    }
                    let st_chain = self.desc_static(d);
                    self.count(if st_chain { "s_buffer_load sites, static descriptor and offset" } else { "s_buffer_load sites, constant offset, descriptor in a register-indexed slot" });
                    result = (0..n).map(|k| Val(Atom::Buf(d, o.wrapping_add(4 * k)), 0)).collect();
                }
                (Ok(Some(d)), ix) => {
                    let f = self.sflags(ix);
                    self.rec.site_index.insert(idx, f);
                    self.site(idx, format!("D{d}+{imm:#x}+register"));
                    if self.recording {
                        let e = &mut self.descs[d as usize];
                        e.used = true;
                        e.reads = true;
                        e.smem_indexed += 1;
                        e.smem_index_flags |= f;
                    }
                    self.count("s_buffer_load sites, register offset");
                    result = (0..n).map(|k| Val(Atom::BufX(d, idx as u32, k as u8), 0)).collect();
                }
                (Err(words), _) => {
                    self.site(idx, "unresolved".into());
                    let f = (0..4).fold(0, |f, k| f | self.sflags(st.s[base + k]));
                    let cat = self.desc_cat(f);
                    self.nonstatic(idx, &format!("s_buffer_load descriptor: {cat}"), words);
                }
            }
        }
        for k in 0..n as usize {
            let v = result.get(k).copied().unwrap_or(Top(F_DYN | if buffer { F_SBUF } else { F_TABLE }));
            self.set_s(st, dst + k, v);
        }
    }

    fn valu(&mut self, st: &mut State, idx: usize, masks: usize) {
        let insts = self.insts;
        let (_, inst) = &insts[idx];
        let name = inst.name();
        // Sources as (operand code, is a scalar register even though the field is 8 bits).
        let mut srcs: Vec<u32> = Vec::new();
        let mut copy_like = inst.ext == Ext::None;
        match inst.format {
            Format::Vop3 | Format::Vop3p => {
                let n = if inst.format == Format::Vop3 { vop3_nsrc(inst) } else if name.contains("fma") { 3 } else { 2 };
                for f in ["src0", "src1", "src2"].iter().take(n) {
                    srcs.push(inst.get(f));
                }
            }
            _ => {
                match inst.ext {
                    Ext::None => srcs.push(inst.get("src0")),
                    Ext::Sdwa(x) => srcs.push(if x >> 23 & 1 == 1 { x & 0xff } else { 256 + (x & 0xff) }),
                    Ext::Dpp16(x) | Ext::Dpp8(x) => srcs.push(256 + (x & 0xff)),
                }
                if inst.format != Format::Vop1 {
                    let s1 = matches!(inst.ext, Ext::Sdwa(x) if x >> 31 & 1 == 1);
                    srcs.push(if s1 { inst.get("vsrc1") } else { 256 + inst.get("vsrc1") });
                }
                // The 48-bit pointer idiom: high dword = sign-extended low word.
                if let Ext::Sdwa(_) = inst.ext {
                    if inst.format == Format::Vop1 && name == "v_mov_b32" && inst.ext_get("src0_sel") == 4 && inst.ext_get("dst_sel") == 6 {
                        copy_like = true;
                        if let (true, Some(&c)) = (self.recording && inst.ext_get("src0_sext") == 1, srcs.first()) {
                            if c >= 256 {
                                let v = st.v[(c - 256) as usize];
                                self.rec.ptr_src.push(v);
                            }
                        }
                    }
                }
            }
        }
        let vals: Vec<VVal> = srcs.iter().map(|&c| self.vsrc(st, inst, c)).collect();
        // Bounds of the sources as the operation sees them (SDWA selects a byte or a word).
        let mut bounds: Vec<u32> = vals.iter().map(|v| self.vbound(*v)).collect();
        let exact: Vec<bool> = vals.iter().map(|v| v.base == VBase::None && v.flags == 0).collect();
        let mut bounded_dst = !matches!(inst.ext, Ext::Dpp16(_) | Ext::Dpp8(_));
        if let Ext::Sdwa(_) = inst.ext {
            let sels: &[&str] = if inst.format == Format::Vop1 { &["src0"] } else { &["src0", "src1"] };
            for (i, s) in sels.iter().enumerate() {
                let sel = inst.ext_get(&format!("{s}_sel"));
                if inst.ext_get(&format!("{s}_sext")) == 1 || sel > 6 {
                    bounds[i] = u32::MAX;
                } else if sel < 4 {
                    bounds[i] = 0xff;
                } else if sel < 6 {
                    bounds[i] = 0xffff;
                }
            }
            bounded_dst = inst.format != Format::Vopc && inst.ext_get("dst_sel") == 6;
        }
        let bound = if bounded_dst { op_bound(name, &bounds, &exact) } else { u32::MAX };
        let sdst = valu_sdst(inst);
        if let Some((reg, mask)) = sdst {
            if mask {
                for k in 0..masks {
                    self.set_s(st, reg + k, Top(F_MASK));
                }
            } else if name == "v_readlane_b32" {
                let v = srcs[0].wrapping_sub(256);
                let lane = self.scode(st, inst, srcs[1], true);
                let r = match lane {
                    Const(l) if v < 256 => match st.lanes.get(&((v as u16) << 8 | l as u16 & 0xff)) {
                        Some(s) => *s,
                        None => Top(self.vflags(vals[0]) | F_LANE),
                    },
                    _ => Top(self.vflags(vals[0]) | F_LANE),
                };
                self.count(if matches!(r, Top(f) if f & F_LANE != 0) { "v_readlane_b32 of vector data" } else { "v_readlane_b32 of a spilled scalar" });
                self.set_s(st, reg, r);
            } else {
                // First active lane of a vector register: never treated as a known scalar.
                self.set_s(st, reg, Top(self.vflags(vals[0]) | F_LANE));
            }
            if !name.contains("_co_") && !name.starts_with("v_mad_") {
                return;
            }
        }
        let d = inst.get("vdst") as usize;
        if name == "v_writelane_b32" {
            let s = self.scode(st, inst, srcs[0], false);
            let lane = self.scode(st, inst, srcs[1], true);
            match lane {
                Const(l) => {
                    st.lanes.insert((d as u16) << 8 | l as u16 & 0xff, s);
                }
                _ => {
                    let keys: Vec<u16> = st.lanes.range((d as u16) << 8..=(d as u16) << 8 | 0xff).map(|(k, _)| *k).collect();
                    for k in keys {
                        st.lanes.remove(&k);
                    }
                }
            }
            if d < st.v.len() {
                let f = self.vflags(st.v[d]) | self.sflags(s) | F_LANE;
                st.v[d] = vtop(f);
            }
            return;
        }
        let all = vals.iter().fold(0, |f, v| f | self.vflags(*v));
        let r = match name {
            "v_mov_b32" if copy_like => vals[0],
            "v_add_co_u32" | "v_add_nc_u32" | "v_add_co_ci_u32" if matches!(inst.ext, Ext::None) => {
                let (a, b) = (vals[0], vals[1]);
                match (a.base != VBase::None, b.base != VBase::None) {
                    (false, false) if a.flags == 0 && b.flags == 0 && name != "v_add_co_ci_u32" => vconst(a.add.wrapping_add(b.add)),
                    (true, false) | (false, true) => {
                        let (p, x) = if a.base != VBase::None { (a, b) } else { (b, a) };
                        if p.flags == 0 && x.flags == 0 && name != "v_add_co_ci_u32" {
                            VVal { base: p.base, add: p.add.wrapping_add(x.add), flags: 0 }
                        } else if name == "v_add_co_ci_u32" && x.flags == 0 && x.add == 0 {
                            // High dword of a 64-bit add: the pointer keeps its identity.
                            p
                        } else {
                            VVal { base: p.base, add: sat(p.add as u64 + x.add as u64), flags: p.flags | self.vflags(x) | F_CALC }
                        }
                    }
                    _ => VVal { base: VBase::None, add: bound, flags: all | F_CALC },
                }
            }
            "v_cndmask_b32" if matches!(inst.ext, Ext::None) => self.vjoin(vals[0], vals[1]),
            _ => VVal { base: VBase::None, add: bound, flags: all | F_CALC },
        };
        let wide = if name.contains("64") { 2 } else { 1 };
        for k in 0..wide {
            self.set_v(st, d + k, r);
        }
    }
}

struct Meta {
    wave: u32,
    threads: String,
    groups: String,
    user_sgprs: usize,
    lds_dw: u32,
    scratch_dw: u32,
    tgid: [bool; 3],
    tid_comps: u32,
    tg_size: bool,
}

fn metadata() -> HashMap<String, Meta> {
    let mut m = HashMap::new();
    for line in std::fs::read_to_string("out/cs.tsv").unwrap_or_default().lines().skip(1) {
        let c: Vec<&str> = line.split('\t').collect();
        if c.len() < 12 {
            continue;
        }
        let tg: Vec<bool> = c[9].trim_matches(['[', ']']).split(", ").map(|b| b == "true").collect();
        m.insert(
            c[0].to_string(),
            Meta {
                wave: c[1].parse().unwrap_or(0),
                threads: c[3].to_string(),
                groups: c[4].to_string(),
                user_sgprs: if c[5].is_empty() { 0 } else { c[5].split(',').count() },
                lds_dw: c[6].parse().unwrap_or(0),
                scratch_dw: c[7].parse().unwrap_or(0),
                tgid: [tg.first() == Some(&true), tg.get(1) == Some(&true), tg.get(2) == Some(&true)],
                tid_comps: c[10].parse().unwrap_or(0),
                tg_size: c[11] == "true",
            },
        );
    }
    m
}

/// What the dispatch puts in scalar register `n` according to the program's metadata.
fn entry_meaning(m: &Meta, n: usize) -> String {
    if n < m.user_sgprs {
        return format!("user data {n}");
    }
    let mut k = m.user_sgprs;
    for (c, en) in m.tgid.iter().enumerate() {
        if *en {
            if n == k {
                return format!("thread group id {}", ["x", "y", "z"][c]);
            }
            k += 1;
        }
    }
    if m.tg_size {
        if n == k {
            return "thread group size".into();
        }
        k += 1;
    }
    if m.scratch_dw > 0 && n == k {
        return "scratch wave offset".into();
    }
    match n {
        106 | 107 => "vcc at entry".into(),
        124 => "m0 at entry".into(),
        126 | 127 => "exec at entry".into(),
        _ => "NOT SET by the dispatch".into(),
    }
}

#[derive(Default)]
struct Tally {
    n: usize,
    progs: BTreeSet<usize>,
    example: String,
}

#[derive(Default)]
struct Summary {
    cats: BTreeMap<String, Tally>,
}

impl Summary {
    fn add(&mut self, key: &str, p: usize, n: usize, example: impl FnOnce() -> String) {
        let t = self.cats.entry(key.to_string()).or_default();
        if t.example.is_empty() {
            t.example = example();
        }
        t.n += n;
        t.progs.insert(p);
    }

    fn print(&self, prefix: &str, title: &str) {
        println!("{title}");
        let mut v: Vec<_> = self.cats.iter().filter(|(k, _)| k.starts_with(prefix)).collect();
        v.sort_by_key(|(_, t)| std::cmp::Reverse(t.n));
        for (k, t) in v {
            println!("  {:8} sites {:5} programs  {}   e.g. {}", t.n, t.progs.len(), &k[prefix.len()..], t.example);
        }
    }
}

fn hist(title: &str, h: &BTreeMap<usize, usize>) {
    let s: Vec<String> = h.iter().map(|(k, n)| format!("{k}: {n}")).collect();
    println!("{title} {}", s.join(", "));
}

pub fn run() -> Result<(), String> {
    std::fs::create_dir_all("out/access").map_err(|e| e.to_string())?;
    let meta = metadata();
    let progs = programs();
    let mut sum = Summary::default();
    let mut totals: BTreeMap<&'static str, usize> = BTreeMap::new();
    let (mut all_static_tables, mut all_static_everything, mut no_tables) = (0usize, 0usize, 0usize);
    let (mut depth_hist, mut tables_hist, mut window_hist): (BTreeMap<usize, usize>, BTreeMap<usize, usize>, BTreeMap<usize, usize>) = Default::default();
    let mut max_depth = (0usize, String::new());
    let mut max_window: BTreeMap<String, (u32, String)> = BTreeMap::new();
    let mut max_table_bytes = (0u32, String::new());
    let mut prog_bytes_hist: BTreeMap<usize, usize> = BTreeMap::new();
    let mut desc_depth_hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut entry_hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut ventry_hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut m0_hist: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut ud_roles: BTreeMap<String, usize> = BTreeMap::new();
    let (mut lds_progs, mut addtid_progs, mut flat_progs) = (0usize, 0usize, [0usize; 4]);
    let mut code_tables = (0usize, 0usize, 0usize);
    let mut waves: BTreeMap<u32, usize> = BTreeMap::new();
    let mut dynamic_tables = 0usize;
    let mut lds_hist: BTreeMap<usize, usize> = BTreeMap::new();
    let mut ptr_progs = (0usize, 0usize);
    let mut dyn_desc: BTreeMap<String, usize> = BTreeMap::new();
    let mut prog_kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut combos: BTreeMap<String, usize> = BTreeMap::new();
    let mut reg_tables: BTreeMap<String, (usize, BTreeSet<usize>)> = BTreeMap::new();
    let mut vbuf_index: BTreeMap<String, usize> = BTreeMap::new();

    for (pi, (h, code)) in progs.iter().enumerate() {
        let (insts, _) = program_insts(code);
        let m = meta.get(h).ok_or_else(|| format!("{h}: not in out/cs.tsv"))?;
        *waves.entry(m.wave).or_default() += 1;
        let nv = super::regs::vgpr_count(&insts).max(3) as usize + 2;
        let mut p = Prog {
            insts: &insts,
            ud: m.user_sgprs as u8,
            wave64: m.wave == 64,
            nodes: vec![],
            node_ix: HashMap::new(),
            descs: vec![],
            desc_ix: HashMap::new(),
            sums: vec![],
            sum_ix: HashMap::new(),
            ands: vec![],
            rec: Rec::default(),
            recording: false,
        };
        // Control-flow graph.
        let at: HashMap<usize, usize> = insts.iter().enumerate().map(|(i, (off, _))| (*off, i)).collect();
        let mut target: Vec<Option<usize>> = vec![None; insts.len()];
        let mut leader = vec![false; insts.len() + 1];
        leader[0] = true;
        for (i, (off, inst)) in insts.iter().enumerate() {
            if inst.format != Format::Sopp {
                continue;
            }
            if matches!(inst.op, 2 | 4..=9) {
                let t = (*off as i64 + 1 + inst.get("simm16") as u16 as i16 as i64) as usize;
                match at.get(&t) {
                    Some(&ti) => {
                        target[i] = Some(ti);
                        leader[ti] = true;
                    }
                    None => p.rec.bad_targets += 1,
                }
                leader[i + 1] = true;
            } else if inst.op == 1 {
                leader[i + 1] = true;
            }
        }
        let starts: Vec<usize> = (0..insts.len()).filter(|&i| leader[i]).collect();
        let block_of: HashMap<usize, usize> = starts.iter().enumerate().map(|(b, &i)| (i, b)).collect();
        let end = |b: usize| starts.get(b + 1).copied().unwrap_or(insts.len());
        let mut entry = State { s: [Top(0); 128], v: vec![vtop(F_CALC); nv], lanes: BTreeMap::new() };
        for r in 0..128 {
            entry.s[r] = Val(Atom::Entry(r as u8), 0);
        }
        for r in 0..nv {
            entry.v[r] = VVal { base: VBase::S(Atom::VEntry(r as u8)), add: 0, flags: 0 };
        }
        let mut input: Vec<Option<State>> = vec![None; starts.len()];
        input[0] = Some(entry);
        let mut work: BTreeSet<usize> = BTreeSet::from([0]);
        let succs = |b: usize| -> Vec<usize> {
            let last = end(b) - 1;
            let inst = &insts[last].1;
            let mut v = Vec::new();
            let (branch, always) = (inst.format == Format::Sopp && matches!(inst.op, 2 | 4..=9), inst.format == Format::Sopp && matches!(inst.op, 1 | 2));
            if branch {
                if let Some(t) = target[last] {
                    v.push(block_of[&t]);
                }
            }
            if !always && last + 1 < insts.len() {
                v.push(block_of[&(last + 1)]);
            }
            v
        };
        while let Some(b) = work.pop_first() {
            let mut st = input[b].clone().unwrap();
            for i in starts[b]..end(b) {
                p.step(&mut st, i);
            }
            for s in succs(b) {
                match &mut input[s] {
                    Some(old) => {
                        if p.join_state(old, &st) {
                            work.insert(s);
                        }
                    }
                    slot => {
                        *slot = Some(st.clone());
                        work.insert(s);
                    }
                }
            }
        }
        p.recording = true;
        let mut unreached = 0;
        for b in 0..starts.len() {
            match input[b].clone() {
                Some(mut st) => {
                    for i in starts[b]..end(b) {
                        p.step(&mut st, i);
                    }
                }
                None => unreached += end(b) - starts[b],
            }
        }

        // The plan.
        let mut out = String::new();
        let addr = |i: usize| insts[i].0 * 4;
        out += &format!("program {h} wave{} code_dw {} instructions {}\n", m.wave, code.len(), insts.len());
        out += &format!(
            "dispatch threads {} groups {} user_sgprs {} tgid {:?} tid_comps {} tg_size {} lds_dw {} scratch_dw {}\n",
            m.threads, m.groups, m.user_sgprs, m.tgid, m.tid_comps, m.tg_size, m.lds_dw, m.scratch_dw
        );
        if unreached > 0 || p.rec.bad_targets > 0 {
            out += &format!("note {unreached} unreachable instructions, {} branch targets outside the program\n", p.rec.bad_targets);
            sum.add("x:unreachable instructions / bad branch targets", pi, unreached + p.rec.bad_targets, || h.clone());
        }
        out += "\nregisters read as the dispatch set them:\n";
        for (&n, &roles) in &p.rec.entry_roles {
            let role = [(1, "pointer"), (2, "descriptor word"), (4, "value")].iter().filter(|(b, _)| roles & b != 0).map(|(_, s)| *s).collect::<Vec<_>>().join("+");
            let meaning = entry_meaning(m, n as usize);
            out += &format!("  s{n:<3} {meaning:24} used as {role}\n");
            let key = if (n as usize) < m.user_sgprs { "user data".to_string() } else { meaning.clone() };
            *entry_hist.entry(key).or_default() += 1;
            if (n as usize) < m.user_sgprs {
                *ud_roles.entry(role).or_default() += 1;
            }
            if meaning.starts_with("NOT SET") {
                sum.add("x:scalar register read that the dispatch does not set", pi, 1, || format!("{h} s{n}"));
            }
        }
        let ve: Vec<String> = p.rec.ventry.iter().map(|n| format!("v{n}")).collect();
        out += &format!("  vector: {}   (thread id components in metadata: {})\n", ve.join(" "), m.tid_comps);
        for &n in &p.rec.ventry {
            let key = if (n as u32) < m.tid_comps { format!("v{n} (thread id)") } else if n < 3 { format!("v{n} (thread id component beyond tid_comps)") } else { "v3+ (not set by the dispatch)".into() };
            *ventry_hist.entry(key).or_default() += 1;
        }
        if p.rec.m0_entry_read {
            sum.add("m:m0 entry value used by something other than a save and restore", pi, 1, || h.clone());
        }
        if m.lds_dw > 0 {
            *lds_hist.entry(m.lds_dw as usize).or_default() += 1;
        }
        if !p.rec.m0_writes.is_empty() || p.rec.m0_entry_read {
            let w: Vec<String> = p.rec.m0_writes.iter().map(|(k, n)| format!("{k} x{n}")).collect();
            out += &format!("  m0: written with {}{}\n", w.join(", "), if p.rec.m0_entry_read { "; entry value read" } else { "" });
            for (k, n) in &p.rec.m0_writes {
                let key = if k.starts_with("constant") || k.starts_with("its entry") { k.clone() } else { "something else".into() };
                let e = m0_hist.entry(key).or_default();
                e.0 += n;
                e.1 += 1;
            }
        }
        for s in &p.rec.setreg {
            out += &format!("  {s}\n");
        }
        if m.lds_dw > 0 || p.rec.ds_addtid + p.rec.ds_other > 0 {
            out += &format!("  lds: {} dwords declared; {} addtid spill accesses, {} other ds_* instructions\n", m.lds_dw, p.rec.ds_addtid, p.rec.ds_other);
            lds_progs += 1;
            addtid_progs += (p.rec.ds_addtid > 0) as usize;
            for (k, n) in &p.rec.addtid_m0 {
                out += &format!("  m0 at addtid accesses: {k} x{n}\n");
                sum.add(&format!("m:m0 at ds_*_addtid is {k}"), pi, *n, || h.clone());
            }
        }
        for (code, n) in &p.rec.special_src {
            let what = match code {
                235 => "src_shared_base",
                237 => "src_private_base",
                251 => "src_vccz",
                252 => "src_execz",
                253 => "src_scc",
                _ => "unknown",
            };
            sum.add(&format!("m:scalar source operand {code} ({what})"), pi, *n, || h.clone());
        }

        // Addresses taken from vector registers. Done first: a scalar base marks its table as used.
        let mut late = String::new();
        late += "\nglobal / flat / scratch / ray intersection (addresses from vector registers):\n";
        let mut seen = [false; 4];
        let flat = std::mem::take(&mut p.rec.flat);
        for f in &flat {
            let inst = &insts[f.idx].1;
            let seg = if inst.format == Format::Flat { inst.get("seg") as usize } else { 3 };
            seen[seg] = true;
            let size = 4 * match inst.name() {
                "global_load_dwordx2" => 2,
                "global_load_dwordx3" => 3,
                "global_load_dwordx4" => 4,
                _ => 1,
            };
            // Offset part of a value: (class for the summary, text for the plan).
            let reach = |v: VVal| -> (String, String) {
                if v.flags == 0 {
                    ("constant offset".into(), format!("+{:#x}", v.add.wrapping_add(f.offset)))
                } else if v.add == u32::MAX {
                    ("offset from data, no static bound".into(), format!("+ unbounded offset from {{{}}}", flag_names(v.flags & !F_CALC)))
                } else {
                    let end = v.add as u64 + f.offset as u64 + size;
                    let class = ["4 KiB", "1 MiB", "256 MiB", "4 GiB"][[1u64 << 12, 1 << 20, 1 << 28, 1 << 32].iter().position(|&l| end <= l).unwrap_or(3)];
                    (format!("offset from data, below {class}"), format!("+ offset below {end:#x} from {{{}}}", flag_names(v.flags & !F_CALC)))
                }
            };
            let (class, detail) = match (seg, f.hi, f.saddr) {
                (1, ..) => {
                    let (c, d) = reach(VVal { base: VBase::None, ..f.lo });
                    (format!("scratch {c}"), format!("{} {d}", p.vval_str(f.lo)))
                }
                (_, Some(hi), _) => {
                    // The high dword names the pointer; the low dword carries the offset.
                    let paired = match (f.lo.base, hi.base) {
                        (VBase::Load(a, i), VBase::Load(b, j)) => a == b && i + 1 == j,
                        (VBase::S(a), VBase::S(b)) => a.next() == Some(b),
                        _ => false,
                    };
                    if paired {
                        let (c, d) = reach(f.lo);
                        (format!("pointer is {}; {c}", p.origin(hi)), format!("pointer {} {d}", p.vval_str(VVal { add: 0, flags: 0, ..f.lo })))
                    } else {
                        let c = format!("pointer not tracked as one value (lane-masked or path-dependent writes); high dword is {}", p.origin(hi));
                        (c, format!("lo {} hi {}", p.vval_str(f.lo), p.vval_str(hi)))
                    }
                }
                (_, None, Some((slo, shi))) => {
                    let (c, d) = reach(VVal { base: VBase::None, ..f.lo });
                    match p.pointer(slo, shi) {
                        Ok((t, add)) => {
                            p.nodes[t as usize].used = true;
                            p.nodes[t as usize].vector_based += 1;
                            let kind = match p.nodes[t as usize].atom.unwrap() {
                                Atom::Pc(_) => "the code's constant data".to_string(),
                                a if p.atom_static(a) => "a static scalar pointer".to_string(),
                                _ => "a scalar pointer from a register-indexed slot".to_string(),
                            };
                            (format!("base is {kind}; vector {c}"), format!("base {} +{add:#x}, vector {} {d}", p.node_name(t), p.vval_str(f.lo)))
                        }
                        Err((cat, e)) => (format!("scalar {cat}; vector {c}"), format!("base {e}, vector {} {d}", p.vval_str(f.lo))),
                    }
                }
                (3, None, None) => {
                    let (c, d) = reach(f.lo);
                    (format!("32-bit node pointer is {}; {c}", p.origin(f.lo)), format!("node {} {d}", p.vval_str(f.lo)))
                }
                _ => ("unexpected form".to_string(), String::new()),
            };
            late += &format!("  @{:#07x} {} : {detail}\n", addr(f.idx), inst.name());
            sum.add(&format!("g:{}: {class}", inst.name().split("_dword").next().unwrap()), pi, 1, || format!("{h}@{:#x}", addr(f.idx)));
        }
        for (s, seen) in seen.iter().enumerate() {
            flat_progs[s] += *seen as usize;
        }
        // Where 48-bit pointers are formed (the high half is a sign-extended loaded word).
        let mut fields: BTreeMap<String, (usize, String)> = BTreeMap::new();
        for v in &p.rec.ptr_src {
            let mut class = p.origin(*v);
            if let VBase::Load(site, k) = v.base {
                let i = &insts[site as usize].1;
                if let (Format::Mubuf, Some(&d), 0) = (i.format, p.rec.site_desc.get(&(site as usize)), v.flags) {
                    let o = i.get("offset") + 4 * (k as u32).saturating_sub(1);
                    class = format!("{class}: bytes +{o:#x}..+{:#x} of a record of the V# at {}", o + 8, p.desc_name(d));
                }
            }
            let text = match v.base {
                VBase::Load(site, k) if v.flags == 0 => {
                    let i = &insts[site as usize].1;
                    match (i.format, p.rec.site_desc.get(&(site as usize))) {
                        (Format::Mubuf, Some(d)) => format!(
                            "D{d} bytes +{:#x}..+{:#x} of the record selected by {}",
                            i.get("offset") + 4 * (k as u32).saturating_sub(1),
                            i.get("offset") + 4 * k as u32 + 4,
                            match (i.get("idxen"), i.get("offen")) {
                                (1, 1) => "index and byte offset registers",
                                (1, 0) => "an index register",
                                (0, 1) => "a byte offset register",
                                _ => "nothing (fixed position)",
                            }
                        ),
                        _ => format!("{} dword {k}", p.vval_str(VVal { base: v.base, add: 0, flags: 0 })),
                    }
                }
                _ => p.vval_str(*v),
            };
            let e = fields.entry(text).or_insert((0, class));
            e.0 += 1;
        }
        if !fields.is_empty() {
            late += "\n48-bit pointers formed from (high half sign-extended from a loaded word):\n";
        }
        let mut all_buffer = !fields.is_empty();
        for (text, (n, class)) in &fields {
            late += &format!("  {text}   x{n}   ({class})\n");
            sum.add(&format!("p:{class}"), pi, *n, || h.clone());
            all_buffer &= class.starts_with("read from a buffer with a static descriptor");
        }
        ptr_progs.0 += !fields.is_empty() as usize;
        ptr_progs.1 += all_buffer as usize;

        out += "\ntables (s_load):\n";
        let mut prog_static = true;
        let mut chains_static = true;
        // What makes this program's memory use more than a static plan.
        let mut kinds: BTreeSet<String> = BTreeSet::new();
        for (s, name) in ["flat_store", "scratch_load", "global_load", "ray intersection on all of memory"].iter().enumerate() {
            if seen[s] {
                kinds.insert(format!("{name} (address from vector registers)"));
            }
        }
        let mut prog_bytes = 0u32;
        let mut ntables = 0;
        for (t, n) in p.nodes.iter().enumerate() {
            if !n.used {
                continue;
            }
            ntables += 1;
            let depth = p.node_depth(t as u16);
            let is_code = matches!(n.atom, Some(Atom::Pc(_)));
            let stat = p.atom_static(n.atom.unwrap());
            chains_static &= stat;
            if !stat {
                dynamic_tables += 1;
            }
            let (lo, hi) = n.loads.keys().fold((u32::MAX, 0u32), |(lo, hi), &(o, c)| (lo.min(o), hi.max(o + 4 * c)));
            out += &format!("  T{t} @ {} = {}   depth {depth}{}", p.atom_str(n.atom.unwrap()), p.node_name(t as u16), if stat { "" } else { "   NOT STATIC" });
            if !n.loads.is_empty() {
                out += &format!("   window [{lo:#x}, {hi:#x})");
            }
            if n.indexed > 0 {
                out += &format!("   + {} register-offset loads, offset from {{{}}}", n.indexed, flag_names(n.index_flags));
            }
            if n.vector_based > 0 {
                out += &format!("   + base of {} global_load sites with a vector offset", n.vector_based);
            }
            if n.indexed > 0 {
                let e = reg_tables.entry(format!("{} ({})", p.node_name(t as u16), index_class(n.index_flags))).or_default();
                e.0 += n.indexed;
                e.1.insert(pi);
                kinds.insert(format!("s_load at a register offset {}", index_class(n.index_flags)));
            }
            out += "\n";
            if let (Some(Atom::Pc(x)), false) = (n.atom, n.loads.is_empty()) {
                let (a, b) = (x * 4 + lo, x * 4 + hi);
                let inside = a as usize >= (insts.last().unwrap().0 + 1) * 4 && b as usize <= code.len() * 4;
                out += &format!("      code bytes [{a:#x}, {b:#x}) of {:#x}: {}\n", code.len() * 4, if inside { "constant data after s_endpgm" } else { "NOT inside the trailing data" });
                code_tables.0 += 1;
                code_tables.1 += inside as usize;
                code_tables.2 = code_tables.2.max((b - a) as usize);
            }
            for (&(o, c), cnt) in &n.loads {
                let mut what = Vec::new();
                for k in 0..c {
                    let a = Atom::Mem(t as u16, o + 4 * k);
                    if let Some(&c) = p.node_ix.get(&a) {
                        if p.nodes[c as usize].used {
                            what.push(format!("+{:#x} pointer to T{c}", o + 4 * k));
                        }
                    }
                    for class in 0..4u8 {
                        if let Some(&d) = p.desc_ix.get(&(a, class, 0)) {
                            if p.descs[d as usize].used {
                                what.push(format!("+{:#x} {} D{d}", o + 4 * k, ["V#", "T#", "S#", "R#", "V#", "V#", "V#"][class as usize]));
                            }
                        }
                    }
                }
                out += &format!("      +{o:#06x} x{c:<2} {cnt:3} loads   {}\n", what.join(", "));
            }
            if !is_code && stat {
                *depth_hist.entry(depth).or_default() += 1;
                if depth > max_depth.0 {
                    max_depth = (depth, format!("{h}: {}", p.node_name(t as u16)));
                }
                if !n.loads.is_empty() {
                    *window_hist.entry((hi as usize).next_power_of_two()).or_default() += 1;
                    prog_bytes += hi - lo;
                    let key = format!("depth {depth}");
                    let e = max_window.entry(key).or_insert((0, String::new()));
                    if hi > e.0 {
                        *e = (hi, format!("{h}: {}", p.node_name(t as u16)));
                    }
                    if hi - lo > max_table_bytes.0 {
                        max_table_bytes = (hi - lo, format!("{h}: {}", p.node_name(t as u16)));
                    }
                }
            }
        }
        *tables_hist.entry(ntables).or_default() += 1;
        *prog_bytes_hist.entry((prog_bytes as usize).next_power_of_two()).or_default() += 1;

        if !p.ands.is_empty() {
            out += "\nmasked pointers (low dword and mask):\n";
            for (i, (x, k)) in p.ands.iter().enumerate() {
                out += &format!("  and{i} = {} & {k:#x}\n", p.atom_str(*x));
            }
        }
        if !p.sums.is_empty() {
            out += "\n64-bit sums:\n";
            for (i, (x, y)) in p.sums.iter().enumerate() {
                out += &format!("  sum{i} = {} + {}\n", p.atom_str(*x), p.atom_str(*y));
            }
        }
        out += "\ndescriptors:\n";
        for (d, e) in p.descs.iter().enumerate() {
            if !e.used {
                continue;
            }
            let class = ["V#", "T#", "S#", "R#", "V#", "V#", "V#"][e.class as usize];
            let depth = p.desc_depth(d as u16);
            let rw = match (e.reads, e.writes) {
                (true, true) => "read+write",
                (false, true) => "write",
                _ => "read",
            };
            let at = match e.built {
                Some((Built::Plus(add), _)) => format!("built:{}+{add:#x}", p.atom_str(e.atom.unwrap())),
                Some(_) => "built:?".to_string(),
                None => p.atom_str(e.atom.unwrap()),
            };
            out += &format!("  D{d} {class} @ {at} = {}   table depth {depth}   {rw}{}\n", p.desc_name(d as u16), if p.desc_static(d as u16) { "" } else { "   NOT STATIC" });
            let stat = p.desc_static(d as u16);
            prog_static &= stat;
            let origin = match e.atom.unwrap() {
                Atom::Pc(_) => "built in registers around the code's constant data".to_string(),
                _ if e.class >= 4 => match e.built {
                    Some((Built::Computed(f), _)) => format!("built in registers: a pointer plus an offset computed {}", index_class(f)),
                    _ if stat => "built in registers around a static pointer".to_string(),
                    _ => "built in registers around a pointer from a register-indexed slot".to_string(),
                },
                Atom::Entry(_) => "in dispatch registers".to_string(),
                Atom::Mem(..) if stat => format!("at a constant offset in a static table, depth {depth}"),
                Atom::Mem(..) => "at a constant offset in a table behind a register-indexed slot".to_string(),
                Atom::Buf(..) if stat => "at a constant offset inside a buffer (s_buffer_load), static chain".to_string(),
                Atom::Buf(..) => "at a constant offset inside a buffer behind a register-indexed slot".to_string(),
                Atom::MemX(..) => "at a register offset in a table".to_string(),
                Atom::BufX(..) => "at a register offset inside a buffer (s_buffer_load)".to_string(),
                _ => "other".to_string(),
            };
            if !stat {
                let how = index_class(p.desc_chain_flags(d as u16));
                let holder = match e.atom.unwrap() {
                    Atom::BufX(b, ..) => format!("in the buffer of the V# at {}", p.desc_name(b)),
                    Atom::MemX(t, ..) => format!("in table {}", p.node_name(t)),
                    _ => "behind another register-indexed slot or a computed base".to_string(),
                };
                *dyn_desc.entry(format!("{class} {holder}, at a register offset {how}")).or_default() += 1;
                kinds.insert(format!("descriptors located by a register offset {how}"));
            }
            if e.class == 0 && !e.uses.is_empty() {
                *vbuf_index.entry(format!("{}, {}", if e.writes { "written" } else { "read only" }, index_class(e.index_flags))).or_default() += 1;
            }
            *desc_depth_hist.entry(format!("{class} {origin}")).or_default() += 1;
            if !e.smem.is_empty() || e.smem_indexed > 0 {
                let (lo, hi) = e.smem.keys().fold((u32::MAX, 0u32), |(lo, hi), &(o, c)| (lo.min(o), hi.max(o + 4 * c)));
                let n: usize = e.smem.values().sum();
                if n > 0 {
                    out += &format!("      s_buffer_load: {n} static loads, window [{lo:#x}, {hi:#x})\n");
                }
                if e.smem_indexed > 0 {
                    out += &format!("      s_buffer_load: {} loads at a register offset from {{{}}} (whole buffer needed)\n", e.smem_indexed, flag_names(e.smem_index_flags));
                    let what = if matches!(e.atom, Some(Atom::Pc(_))) { "in the code's constant data" } else { "in a buffer" };
                    sum.add(&format!("b:{what}, offset {}", index_class(e.smem_index_flags)), pi, e.smem_indexed, || format!("{h} D{d}"));
                }
                let mut ptrs = Vec::new();
                for (&(o, c), _) in &e.smem {
                    for k in 0..c {
                        if let Some(&t) = p.node_ix.get(&Atom::Buf(d as u16, o + 4 * k)) {
                            if p.nodes[t as usize].used {
                                ptrs.push(format!("+{:#x} pointer to T{t}", o + 4 * k));
                            }
                        }
                        for class in 0..4u8 {
                            if let Some(&x) = p.desc_ix.get(&(Atom::Buf(d as u16, o + 4 * k), class, 0)) {
                                if p.descs[x as usize].used {
                                    ptrs.push(format!("+{:#x} {} D{x}", o + 4 * k, ["V#", "T#", "S#", "R#", "V#", "V#", "V#"][class as usize]));
                                }
                            }
                        }
                    }
                }
                if !ptrs.is_empty() {
                    out += &format!("      holds {}\n", ptrs.join(", "));
                }
            }
            if let (Some(Atom::Pc(x)), Some((Built::Plus(add), Const(size)))) = (e.atom, e.built) {
                let (a, b) = (x * 4 + add, x * 4 + add + size);
                let inside = a as usize >= (insts.last().unwrap().0 + 1) * 4 && b as usize <= code.len() * 4;
                out += &format!("      code bytes [{a:#x}, {b:#x}) of {:#x}: {}\n", code.len() * 4, if inside { "constant data after s_endpgm" } else { "NOT inside the trailing data" });
                code_tables.0 += 1;
                code_tables.1 += inside as usize;
                code_tables.2 = code_tables.2.max(size as usize);
            }
            if !e.uses.is_empty() {
                let u: Vec<String> = e.uses.iter().map(|(k, n)| format!("{k} x{n}")).collect();
                out += &format!("      {}", u.join(", "));
                if e.class == 0 {
                    out += &format!("   index/offset from {{{}}}, largest immediate offset {:#x}", flag_names(e.index_flags), e.max_imm);
                }
                out += "\n";
            }
        }

        out += &late;

        out += "\nnot static:\n";
        let mut table_static = true;
        for (i, cat, detail) in &p.rec.nonstatic {
            if !cat.starts_with("s_load: register offset") {
                kinds.insert(format!("unresolved: {}", cat.split(':').next().unwrap()));
            }
            out += &format!("  @{:#07x} {}: {cat}: {detail}\n", addr(*i), insts[*i].1.name());
            prog_static = false;
            table_static &= !cat.starts_with("s_load:");
            sum.add(&format!("n:{cat}"), pi, 1, || format!("{h}@{:#x}", addr(*i)));
        }
        if ntables == 0 {
            no_tables += 1;
        }
        if kinds.is_empty() {
            *prog_kinds.entry("nothing: tables and descriptors at constant places, no memory addressed from vector registers".into()).or_default() += 1;
        }
        out += "\nbeyond a static plan:\n";
        for k in &kinds {
            out += &format!("  {k}\n");
            *prog_kinds.entry(k.clone()).or_default() += 1;
        }
        *combos.entry(if kinds.is_empty() { "nothing".to_string() } else { kinds.iter().cloned().collect::<Vec<_>>().join(" + ") }).or_default() += 1;
        out += "\nsites:\n";
        let mut sites = std::mem::take(&mut p.rec.sites);
        sites.sort();
        for (i, what) in &sites {
            out += &format!("  @{:#07x} {} {what}\n", addr(*i), insts[*i].1.name());
        }
        all_static_tables += (table_static && chains_static) as usize;
        all_static_everything += prog_static as usize;
        for (k, n) in &p.rec.counts {
            *totals.entry(k).or_default() += n;
        }
        std::fs::write(format!("out/access/{h}.txt"), out).map_err(|e| e.to_string())?;
    }

    println!("{} programs; wave size {:?}", progs.len(), waves);
    println!();
    println!("site counts (reachable code):");
    for (k, n) in &totals {
        println!("  {n:8}  {k}");
    }
    println!();
    println!("s_load pointer chains:");
    println!("  {all_static_tables} of {} programs have only static s_load chains ({no_tables} use no table at all)", progs.len());
    println!("  {all_static_everything} programs have every table and descriptor at a constant place (they may still address memory from vector registers)");
    hist("  tables per program:", &tables_hist);
    hist("  tables by depth (pointer hops from the dispatch registers):", &depth_hist);
    println!("  deepest: depth {} in {}", max_depth.0, max_depth.1);
    println!("  (static tables only; {dynamic_tables} more tables are reached through a register-indexed slot)");
    hist("  tables by window end, rounded up to a power of two (bytes):", &window_hist);
    for (k, (hi, ex)) in &max_window {
        println!("  largest window end at {k}: {hi:#x} in {ex}");
    }
    println!("  largest single window: {:#x} bytes in {}", max_table_bytes.0, max_table_bytes.1);
    hist("  table bytes to capture per program, rounded up to a power of two:", &prog_bytes_hist);
    println!("  code-relative constant tables: {} ({} entirely inside the data after s_endpgm), largest window {:#x} bytes", code_tables.0, code_tables.1, code_tables.2);
    println!("  s_load at a register offset, by table:");
    let mut rt: Vec<_> = reg_tables.iter().collect();
    rt.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    for (k, (n, pr)) in rt {
        println!("    {n:6} sites {:4} programs  {k}", pr.len());
    }
    println!();
    println!("programs by what they need beyond a static plan (a program can be in several lines):");
    let mut pk: Vec<_> = prog_kinds.iter().collect();
    pk.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    for (k, n) in pk {
        println!("  {n:5}  {k}");
    }
    println!("the most common exact combinations ({} in all):", combos.len());
    let mut cv: Vec<_> = combos.iter().collect();
    cv.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
    for (k, n) in cv.iter().take(10) {
        println!("  {n:5}  {k}");
    }
    println!();
    sum.print("n:", "sites that are not static (per category):");
    println!();
    println!("descriptors by kind and where they live:");
    for (k, n) in &desc_depth_hist {
        println!("  {n:8}  {k}");
    }
    println!("descriptors that are not at a constant place, by what locates them:");
    for (k, n) in &dyn_desc {
        println!("  {n:8}  {k}");
    }
    println!("buffers used by buffer_* / tbuffer_*, by what their vector index or offset depends on:");
    for (k, n) in &vbuf_index {
        println!("  {n:8}  {k}");
    }
    sum.print("b:", "s_buffer_load with a register offset (position in the buffer dynamic):");
    println!();
    println!(
        "memory addressed from vector registers: {} programs use global_load, {} flat_store, {} scratch_load, {} image_bvh*_intersect_ray with an all-of-memory resource",
        flat_progs[2], flat_progs[0], flat_progs[1], flat_progs[3]
    );
    sum.print("g:", "address origins per site:");
    println!();
    println!(
        "{} programs form 48-bit pointers from loaded words; in {} of them every such pointer comes from a buffer with a static descriptor",
        ptr_progs.0, ptr_progs.1
    );
    sum.print("p:", "pointer formation sites by where the high half was loaded from:");
    println!();
    println!("dispatch conventions as read by the code:");
    for (k, n) in &entry_hist {
        println!("  {n:8}  scalar registers read: {k}");
    }
    for (k, n) in &ud_roles {
        println!("  {n:8}  user-data registers used as {k}");
    }
    for (k, n) in &ventry_hist {
        println!("  {n:8}  programs reading {k}");
    }
    for (k, (n, pr)) in &m0_hist {
        println!("  {n:8}  m0 writes of {k} ({pr} programs)");
    }
    println!("  {lds_progs} programs declare or use LDS, {addtid_progs} of them use ds_*_addtid spill slots (m0 is the base)");
    hist("  declared LDS size in dwords: programs:", &lds_hist);
    sum.print("m:", "other state the code depends on:");
    sum.print("x:", "anomalies:");
    println!();
    println!("per-program plans written to out/access/<hash>.txt");
    Ok(())
}
