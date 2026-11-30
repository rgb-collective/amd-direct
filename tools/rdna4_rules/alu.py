"""Expected gfx1200 text for the arithmetic lowerings done in src/isa/rdna4/mod.rs.
This module is the fallback: it is asked last, and for anything it does not special-case it
expects the same text with only the mnemonic renamed."""
import re
from .common import split_ops, rename, fmt_imm, num

MADS = ("v_mad_f32", "v_mac_f32_e32", "v_mac_f32_e64", "v_madmk_f32", "v_madak_f32")

def expect(o, ctx):
    mn, ops, mods = split_ops(o)
    tmp = f"v{ctx.tmp}"
    if mn in MADS:
        if mn == "v_mad_f32": d, a, b, c = ops
        elif mn.startswith("v_mac"): d, a, b = ops; c = d
        else: d, a, b, c = ops
        return [f"v_mul_f32_e64 {tmp}, {a}, {b}", f"v_add_f32_e64 {d}, {tmp}, {c} {mods}".strip()]
    if mn.startswith("s_cmpk_"):
        v = num(ops[1])
        if mn.endswith("i32") and v >= 0x8000: v |= 0xFFFF0000
        return [f"{mn.replace('s_cmpk_', 's_cmp_')} {ops[0]}, {fmt_imm(v)}"]
    if mn == "s_waitcnt":
        out = []
        # A counter at its maximum (vmcnt 63, expcnt 7, lgkmcnt 63) means "do not wait".
        cnt = lambda name, top: next((int(m.group(1)) for m in [re.search(name + r"\((\d+)\)", o)] if m and int(m.group(1)) != top), None)
        if cnt("vmcnt", 63) is not None: out += ["s_wait_loadcnt 0x0", "s_wait_samplecnt 0x0", "s_wait_bvhcnt 0x0"]
        if cnt("expcnt", 7) is not None: out.append(f"s_wait_expcnt {cnt('expcnt', 7):#x}")
        if cnt("lgkmcnt", 63) is not None: out += ["s_wait_dscnt 0x0", "s_wait_kmcnt 0x0"]
        return out
    if mn == "s_waitcnt_vscnt": return [f"s_wait_storecnt {num(ops[1]):#x}"]
    if mn == "s_barrier": return ["s_barrier_signal -1", "s_barrier_wait 0xffff"]
    if mn == "s_inst_prefetch": return []
    return [rename(o)]
