#!/usr/bin/env python3
"""Compares LLVM's text of each PS5 program (gfx1013, out/oracle2) with LLVM's text of its lowered
form (target cpu, e.g. out/rdna2/oracle): every instruction must read the same, except the
multiply-adds (now a mul + add pair), branch offsets, PC-relative literals and branch islands.
Usage: compare_lowered.py out/oracle2 out/rdna2/oracle"""
import glob, os, re, sys
MADS = ("v_mad_f32", "v_mac_f32_e32", "v_mac_f32_e64", "v_madmk_f32", "v_madak_f32")
bad = same = pairs = 0
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.txt"))):
    old = open(f).read().split("\n")[:-1]
    new = open(os.path.join(sys.argv[2], os.path.basename(f))).read().split("\n")[:-1]
    j = 0
    getpc = False
    for i, o in enumerate(old):
        while new[j] == "s_branch 1" and o != "s_branch 1":
            j += 2
        mn = o.split(" ")[0]
        if mn in MADS:
            if not (new[j].startswith("v_mul_f32_e64") and new[j + 1].startswith("v_add_f32_e64")):
                bad += 1; print(os.path.basename(f), i, o, "->", new[j], "|", new[j + 1])
            pairs += 1; j += 2; continue
        n = new[j]; j += 1
        if mn.startswith(("s_branch", "s_cbranch")) or (getpc and mn == "s_add_u32"):
            ok = n.split(" ")[0] == mn
        else:
            ok = n == o
        getpc = mn == "s_getpc_b64"
        same += ok
        if not ok:
            bad += 1
            if bad < 10: print(os.path.basename(f), i, repr(o), "->", repr(n))
    if j != len(new):
        bad += 1; print(os.path.basename(f), "length", j, len(new))
print(f"{same} instructions read the same, {pairs} multiply-adds are mul+add pairs, {bad} differences")
sys.exit(bad != 0)
