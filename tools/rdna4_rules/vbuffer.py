"""Expected gfx1200 text for the buffer instructions (MUBUF and MTBUF, lowered to the GFX12
VBUFFER encoding in src/isa/rdna4/vbuffer.rs).

A PS5 buffer instruction reads, in LLVM's gfx1013 syntax,

    <mnemonic> vdata, vaddr|off, s[n:n+3], soffset [format:[F]] [idxen] [offen] [offset:N] [glc] [slc] [dlc] [tfe]

and lowers to one GFX12 instruction with the same registers, addressing mode and offset:

    <new mnemonic> vdata, vaddr|off, s[n:n+3], soffset [format:[F]] [idxen] [offen] [offset:N] [th:T] [scope:S] [tfe]

The exception is a format store of fewer than four components (see WIDEN below).

What changes:

- The mnemonic (NAMES below; the two columns are the names LLVM gives one instruction).
- soffset: GFX12 takes a register only. The constant 0 becomes `null`, which reads as zero;
  any other constant has no form.
- The cache bits. GFX10: a load is CU scope, SE scope with glc, device scope with glc+dlc; a
  store is CU scope, device scope with glc; an atomic is always device scope and glc means
  "return the value before the operation". GFX12 spells these as a scope (CU is the default and
  is not printed) and, for the returning atomic, th:TH_ATOMIC_RETURN.
- format: (MTBUF) is printed by name on both sides; a name GFX12 lacks has no form.
- WIDEN: a format store converts to a format that may have more components than the instruction
  supplies. The PS5 writes zero to those; GFX12 writes a copy of the first component. So the
  store is made from a copy of the data in the spare VGPRs, completed with zeros to all four
  components, with the xyzw form of the instruction:
    32-bit data, one VGPR per component: v_mov each supplied component, v_mov 0 the rest.
    d16 data, two components per VGPR (low half first): x alone is masked to the low half, xy is
    copied, xyz masks the second VGPR; the next VGPR is zero. d16_hi_x has its one component in
    the high half, which is shifted down.
"""
import re

_SIZE = {"dword": "b32", "dwordx2": "b64", "dwordx3": "b96", "dwordx4": "b128"}
_SUB = {"ubyte": "u8", "sbyte": "i8", "ushort": "u16", "sshort": "i16"}
_ATOMIC = {"swap": "swap_b", "cmpswap": "cmpswap_b", "add": "add_u", "sub": "sub_u", "smin": "min_i", "umin": "min_u",
           "smax": "max_i", "umax": "max_u", "and": "and_b", "or": "or_b", "xor": "xor_b", "inc": "inc_u", "dec": "dec_u"}

NAMES = {}
for _c in ("x", "xy", "xyz", "xyzw"):
    for _t in ("buffer", "tbuffer"):
        for _d in ("load", "store"):
            NAMES[f"{_t}_{_d}_format_{_c}"] = f"{_t}_{_d}_format_{_c}"
            NAMES[f"{_t}_{_d}_format_d16_{_c}"] = f"{_t}_{_d}_d16_format_{_c}"
NAMES["buffer_load_format_d16_hi_x"] = "buffer_load_d16_hi_format_x"
NAMES["buffer_store_format_d16_hi_x"] = "buffer_store_d16_hi_format_x"
for _o, _n in _SIZE.items():
    NAMES[f"buffer_load_{_o}"] = f"buffer_load_{_n}"
    NAMES[f"buffer_store_{_o}"] = f"buffer_store_{_n}"
for _o, _n in _SUB.items():
    NAMES[f"buffer_load_{_o}"] = f"buffer_load_{_n}"
for _o, _n in (("ubyte", "u8"), ("sbyte", "i8"), ("short", "b16")):
    NAMES[f"buffer_load_{_o}_d16"] = f"buffer_load_d16_{_n}"
    NAMES[f"buffer_load_{_o}_d16_hi"] = f"buffer_load_d16_hi_{_n}"
for _o, _n in (("byte", "b8"), ("short", "b16")):
    NAMES[f"buffer_store_{_o}"] = f"buffer_store_{_n}"
    NAMES[f"buffer_store_{_o}_d16_hi"] = f"buffer_store_d16_hi_{_n}"
for _o, _n in _ATOMIC.items():
    NAMES[f"buffer_atomic_{_o}"] = f"buffer_atomic_{_n}32"
    NAMES[f"buffer_atomic_{_o}_x2"] = f"buffer_atomic_{_n}64"
# GFX12 has two float minimum/maximum families; the one with GFX10's behaviour is "num".
NAMES["buffer_atomic_fmin"] = "buffer_atomic_min_num_f32"
NAMES["buffer_atomic_fmax"] = "buffer_atomic_max_num_f32"

# Buffer formats GFX11 and later no longer have.
GONE = {f"BUF_FMT_{l}_{t}" for l in ("10_11_11", "11_11_10") for t in ("UNORM", "SNORM", "USCALED", "SSCALED", "UINT", "SINT")}
GONE |= {"BUF_FMT_10_10_10_2_USCALED", "BUF_FMT_10_10_10_2_SSCALED"}

_REG = re.compile(r"(s\d+|ttmp\d+|m0|null|vcc_lo|vcc_hi|exec_lo|exec_hi)$")


def _none(why):
    return [f"<no GFX12 form: {why}>"]


def expect(o, ctx):
    mn, _, rest = o.partition(" ")
    if not (mn.startswith("buffer_") or mn.startswith("tbuffer_")):
        return None
    if mn not in NAMES:
        return _none("instruction")
    ops = rest.split(", ")
    if len(ops) != 4:
        return _none("operands")
    vdata, vaddr, srsrc, tail = ops
    soffset, *words = tail.split(" ")
    if soffset == "0": soffset = "null"
    elif not _REG.match(soffset): return _none("soffset constant")

    kind = "atomic" if "_atomic_" in mn else "load" if "_load_" in mn else "store"
    keep, cache, tfe = [], set(), False
    for w in words:
        if w in ("glc", "slc", "dlc"): cache.add(w)
        elif w == "tfe": tfe = True
        elif w in ("idxen", "offen") or re.match(r"offset:\d+$", w): keep.append(w)
        elif re.match(r"format:\[\w+\]$", w):
            if w[8:-1] in GONE: return _none("format")
            keep.append(w)
        else: return _none(w)

    if kind == "atomic":
        if cache - {"glc"}: return _none("cache bits")
        policy = (["th:TH_ATOMIC_RETURN"] if "glc" in cache else []) + ["scope:SCOPE_DEV"]
    else:
        scope = {
            ("load", frozenset()): None,
            ("load", frozenset({"glc"})): "SCOPE_SE",
            ("load", frozenset({"glc", "dlc"})): "SCOPE_DEV",
            ("store", frozenset()): None,
            ("store", frozenset({"glc"})): "SCOPE_DEV",
        }.get((kind, frozenset(cache)), "")
        if scope == "": return _none("cache bits")
        policy = [f"scope:{scope}"] if scope else []
    if tfe and mn.startswith("tbuffer"): return _none("tfe")
    pre, new = [], NAMES[mn]
    m = re.match(r"(t?buffer_store_format_)(d16_hi_|d16_)?(x|xy|xyz)$", mn)
    if m:
        d16, n, t = m.group(2), len(m.group(3)), ctx.tmp
        a = int(re.match(r"v\[?(\d+)", vdata).group(1))
        mov = lambda d, src: f"v_mov_b32_e32 v{d}, {src}"
        low = lambda d, src: f"v_and_b32_e32 v{d}, 0xffff, v{src}"
        if not d16:
            pre = [mov(t + k, f"v{a + k}" if k < n else "0") for k in range(4)]
            vdata = f"v[{t}:{t + 3}]"
        else:
            if d16 == "d16_hi_": pre = [f"v_lshrrev_b32_e32 v{t}, 16, v{a}", mov(t + 1, "0")]
            elif n == 1: pre = [low(t, a), mov(t + 1, "0")]
            elif n == 2: pre = [mov(t, f"v{a}"), mov(t + 1, "0")]
            else: pre = [mov(t, f"v{a}"), low(t + 1, a + 1)]
            vdata = f"v[{t}:{t + 1}]"
        new = NAMES[m.group(1) + ("d16_" if d16 else "") + "xyzw"]
    return pre + [" ".join([f"{new} {vdata}, {vaddr}, {srsrc}, {soffset}"] + keep + policy + (["tfe"] if tfe else []))]
