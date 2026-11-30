"""Expected gfx1200 text for SDWA instructions (src/isa/rdna4/sdwa.rs). RDNA 4 has no SDWA.

What an SDWA instruction means, and the plain instructions that say the same:
- Each source is a VGPR, scalar register or inline constant, optionally only one byte or word of
  it (srcN_sel), zero- or sign-extended. A sub-dword source is first extracted into a spare VGPR
  (v_bfe_u32 / v_bfe_i32; src0 into tmp, src1 into tmp+1). One case has no such extraction: an
  inline float constant in a 16-bit operation is the 16-bit value (1.0 is 0x3c00), and the
  selector applies to that, while v_bfe_u32 would see the 32-bit value (0x3f800000).
- The operation is then the e64 form of the same opcode, which takes scalar operands, neg/abs,
  clamp and the output multiplier. v_cndmask_b32 names its mask (VCC), v_add_co_ci_u32 its
  carry-out and carry-in (VCC), a compare its destination, v_cmpx none (it writes EXEC).
- dst_sel DWORD: the result is the whole register. For a 16-bit result that means zero-extended,
  so the operation writes tmp+2 and v_bfe_u32 makes the destination from it.
- dst_sel byte/word with UNUSED_PRESERVE: the result goes to tmp+2 and v_bfi_b32 inserts its low
  bits into that field of the destination (shifted into place first unless the field is at bit 0).
- v_mov_b32 is the source value itself: with a DWORD destination the extraction writes the
  destination directly (or a plain move does); with a sub-dword destination the value is inserted.

LLVM cannot decode v_mov_b32 with neg/abs (old text '<invalid>'), so the comparison skips those;
the hardware test `amd-direct sdwa-hw` covers them, as it covers the meaning of everything here.
"""
import re
from .common import split_ops, base, fmt_imm

# Renamed on GFX12 but absent from the shared rename table (they occur only in SDWA form).
RENAMED = {"v_min_f16": "v_min_num_f16"}
FIELD = {"BYTE_0": (0, 8), "BYTE_1": (8, 8), "BYTE_2": (16, 8), "BYTE_3": (24, 8), "WORD_0": (0, 16), "WORD_1": (16, 16)}
UNSUPPORTED = ["<no SDWA rule for this form>"]

def e64(name):
    return RENAMED.get(name, base.get(name, name)) + "_e64"

def narrow_result(name):
    """A 16-bit result: the first type of a conversion's name, the last of any other."""
    types = [t for t in name.split("_") if len(t) == 3 and t[0] in "fiu" and t[1:].isdigit()]
    if not types: return False
    return (types[0] if name.startswith("v_cvt_") else types[-1]).endswith("16")

def source_16bit(name):
    """The sources are 16 bits wide: the last type in the name (v_cvt_f32_f16 reads an f16)."""
    return name.rsplit("_", 1)[-1].endswith("16")

def parse_src(text):
    """(operand, neg, abs, sext) of a source as LLVM writes it: -|sext(v1)|, -1.0, s4 ..."""
    neg = text.startswith("-") and not text[1:2].isdigit()
    if neg: text = text[1:]
    ab = text.startswith("|")
    if ab: text = text[1:-1]
    sext = text.startswith("sext(")
    if sext: text = text[5:-1]
    return text, neg, ab, sext

def with_mods(reg, neg, ab):
    if ab: reg = f"|{reg}|"
    return "-" + reg if neg else reg

def expect(o, ctx):
    mn = o.split(" ", 1)[0]
    if not mn.endswith("_sdwa"): return None
    name = mn[:-5]
    words = o.split(" ")[1:]
    sel = {}
    while words and words[-1].split(":")[0] in ("dst_sel", "dst_unused", "src0_sel", "src1_sel"):
        k, v = words.pop().split(":"); sel[k] = v
    _, ops, mods = split_ops(" ".join([mn] + words))
    tmp = ctx.tmp
    compare = name.startswith("v_cmp")
    # Operand layout of the old text.
    if name.startswith("v_cmpx"): dst, srcs, tail = None, ops, []
    elif compare: dst, srcs, tail = ops[0], ops[1:], []
    elif name == "v_cndmask_b32": dst, srcs, tail = ops[0], ops[1:3], [ops[3]]
    elif name == "v_add_co_ci_u32": dst, srcs, tail = ops[0], ops[2:4], [ops[4]]
    else: dst, srcs, tail = ops[0], ops[1:], []
    out, vals, extracted = [], [], False
    for k, s in enumerate(srcs):
        reg, neg, ab, sext = parse_src(s)
        field = sel[f"src{k}_sel"]
        if field != "DWORD":
            if source_16bit(name) and re.fullmatch(r"-?\d+\.\d+", reg): return UNSUPPORTED
            first, width = FIELD[field]
            out.append(f"v_bfe_{'i' if sext else 'u'}32 v{tmp + k}, {reg}, {first}, {width}")
            reg, extracted = f"v{tmp + k}", True
        elif sext: return UNSUPPORTED
        vals.append(with_mods(reg, neg, ab))
    if compare:
        out.append(f"{e64(name)} {', '.join(([dst] if dst else []) + vals)}")
        return out
    whole = sel["dst_sel"] == "DWORD"
    if sel["dst_unused"] != ("UNUSED_PAD" if whole else "UNUSED_PRESERVE"): return UNSUPPORTED
    result = f"v{tmp + 2}"
    if name == "v_mov_b32":
        if mods: return UNSUPPORTED
        if whole:
            if extracted: out[-1] = out[-1].replace(f"v{tmp},", dst + ",", 1)
            else: out.append(f"v_mov_b32_e64 {dst}, {vals[0]}")
            return out
        value = vals[0]
    else:
        direct = whole and not narrow_result(name)
        operands = [dst if direct else result] + ([tail[0]] if name == "v_add_co_ci_u32" else []) + vals + tail
        out.append(f"{e64(name)} {', '.join(operands)} {mods}".strip())
        if direct: return out
        if whole: return out + [f"v_bfe_u32 {dst}, {result}, 0, 16"]
        value = result
    first, width = FIELD[sel["dst_sel"]]
    if first:
        out.append(f"v_lshlrev_b32_e64 {result}, {first}, {value}")
        value = result
    out.append(f"v_bfi_b32 {dst}, {fmt_imm(((1 << width) - 1) << first)}, {value}, {dst}")
    return out
