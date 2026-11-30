#!/usr/bin/env python3
"""Checks the RDNA 4 lowering against LLVM. For each PS5 instruction, out/oracle2 has LLVM's
gfx1013 text and out/rdna4/oracle has LLVM's gfx1200 text of what it was lowered to
(out/rdna4/split/<hash>.status says which instructions are lowered). They must read the same,
modulo: mnemonic renames (out/rdna4/renames.tsv), and the expansions below.
Usage: compare_rdna4.py"""
import glob, os, re, sys, collections
ren = dict(l.rstrip("\n").split("\t") for l in open("out/rdna4/renames.tsv"))
def strip(m):
    for s in ("_e32", "_e64"):
        if m.endswith(s): return m[:-len(s)], s
    return m, ""
base = {strip(a)[0]: strip(b)[0] for a, b in ren.items()}
OUTMODS = ("clamp", "mul:2", "mul:4", "div:2")
MADS = ("v_mad_f32", "v_mac_f32_e32", "v_mac_f32_e64", "v_madmk_f32", "v_madak_f32")
def split_ops(text):
    mn, _, rest = text.partition(" "); words = rest.split(" "); mods = []
    while words and words[-1] in OUTMODS: mods.insert(0, words.pop())
    return mn, [o.strip() for o in " ".join(words).split(",")], " ".join(mods)
def rename(text):
    mn, sp, rest = text.partition(" ")
    b, suf = strip(mn)
    return base.get(b, b) + suf + sp + rest
def num(s): return int(s, 0)
def expect(o, tmp):
    """The gfx1200 texts the PS5 instruction `o` should lower to."""
    mn, ops, mods = split_ops(o)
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
        # A counter at its maximum (vmcnt 63, expcnt 7, lgkmcnt 15) means "do not wait".
        cnt = lambda name, top: next((int(m.group(1)) for m in [re.search(name + r"\((\d+)\)", o)] if m and int(m.group(1)) != top), None)
        if cnt("vmcnt", 63) is not None: out += ["s_wait_loadcnt 0x0", "s_wait_samplecnt 0x0", "s_wait_bvhcnt 0x0"]
        if cnt("expcnt", 7) is not None: out.append(f"s_wait_expcnt {cnt('expcnt', 7):#x}")
        if cnt("lgkmcnt", 15) is not None: out += ["s_wait_dscnt 0x0", "s_wait_kmcnt 0x0"]
        return out
    if mn == "s_waitcnt_vscnt": return [f"s_wait_storecnt {num(ops[1]):#x}"]
    if mn == "s_barrier": return ["s_barrier_signal -1", "s_barrier_wait 0xffff"]
    if mn == "s_inst_prefetch": return []
    return [rename(o)]
def fmt_imm(v):
    # LLVM prints small integers in decimal and the rest in hex.
    if v <= 64: return str(v)
    if v >= 0xFFFFFFF0: return str(v - (1 << 32))
    return f"{v:#x}"
bad = collections.Counter(); ex = {}; ok = skipped = 0
for f in sorted(glob.glob("out/oracle2/*.txt")):
    h = os.path.basename(f)[:-4]
    old = open(f).read().split("\n")[:-1]
    new = open(f"out/rdna4/oracle/{h}.txt").read().split("\n")[:-1]
    status = open(f"out/rdna4/split/{h}.status").read()
    tmp = None
    for o, n, s in zip(old, new, status):
        if s == "0" or o.startswith("<"):
            skipped += 1; continue
        got = [x for x in n[8:-1].split(" | ") if x] if n.startswith("<multi:") else [n]
        if o.split(" ")[0] in MADS and got: tmp = got[0].split(" ")[1].rstrip(",")
        want = expect(o, tmp)
        if got == want: ok += 1
        else:
            k = o.split(" ")[0]; bad[k] += 1
            ex.setdefault(k, f"{o}  =>  got {got}  want {want}")
print(f"{ok} lowered instructions read as expected, {sum(bad.values())} do not, {skipped} not lowered yet")
for k, n in bad.most_common(40): print(f"  {n:7} {ex[k]}")
sys.exit(1 if bad else 0)
