"""Expected gfx1200 text for the scalar memory loads (src/isa/rdna4/smem.rs).

A PS5 load reads `n` dwords at base + offset + index into consecutive scalar registers. The same
load on gfx1200 has a new name and LLVM spells its address operand differently:

    gfx1013                                   gfx1200
    s_load_dword s5, s[2:3], 0x10             s_load_b32 s5, s[2:3], 0x10
    s_load_dword s5, s[2:3], null             s_load_b32 s5, s[2:3], 0x0             (no index, offset 0)
    s_load_dword s5, s[2:3], s7               s_load_b32 s5, s[2:3], s7 offset:0x0
    s_load_dword s5, s[2:3], s7 offset:0x10   s_load_b32 s5, s[2:3], s7 offset:0x10

Registers keep their names (m0 and null swap numbers, not meaning). The offset is a byte offset
printed in hex on both; a negative one (s_load with an index register only) stays the same value.
Loads with glc/dlc, a negative offset in any other form, or an offset that is not a multiple of 4
have no specified lowering."""
import re

NAMES = {
    "s_load_dword": "s_load_b32", "s_load_dwordx2": "s_load_b64", "s_load_dwordx4": "s_load_b128",
    "s_load_dwordx8": "s_load_b256", "s_load_dwordx16": "s_load_b512",
    "s_buffer_load_dword": "s_buffer_load_b32", "s_buffer_load_dwordx2": "s_buffer_load_b64",
    "s_buffer_load_dwordx4": "s_buffer_load_b128", "s_buffer_load_dwordx8": "s_buffer_load_b256",
    "s_buffer_load_dwordx16": "s_buffer_load_b512",
}
IMM = r"-?0x[0-9a-f]+"
ADDR = re.compile(rf"^(?:(?P<imm>{IMM})|(?P<index>[a-z_0-9]+)(?: offset:(?P<off>{IMM}))?)$")

def expect(o, ctx):
    mn, _, rest = o.partition(" ")
    if mn not in NAMES: return None
    unspecified = [f"<no lowering specified: {o}>"]
    ops = [x.strip() for x in rest.split(",")]
    if len(ops) != 3: return unspecified
    dst, base, addr = ops
    m = ADDR.match(addr)          # anything else (glc, dlc) does not match
    if not m: return unspecified
    if m["imm"] is not None: index, offset = None, int(m["imm"], 16)
    else:
        index, offset = m["index"], int(m["off"] or "0x0", 16)
        if index == "null": index = None   # the null register as index means "no index"
    if offset % 4: return unspecified
    if offset < 0 and (index is None or mn.startswith("s_buffer_")): return unspecified
    off = f"-{-offset:#x}" if offset < 0 else f"{offset:#x}"
    return [f"{NAMES[mn]} {dst}, {base}, " + (off if index is None else f"{index} offset:{off}")]
