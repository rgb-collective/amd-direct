#!/usr/bin/env python3
"""Checks the RDNA 4 lowering against LLVM. For each PS5 instruction, out/oracle2 has LLVM's
gfx1013 text and out/rdna4/oracle has LLVM's gfx1200 text of what it was lowered to
(out/rdna4/split/<hash>.status: the spare VGPR number, then one char per instruction, 1 = lowered).
They must read the same, modulo mnemonic renames (out/rdna4/renames.tsv) and the expansions the
rule modules in tools/rdna4_rules/ describe. Each rule module has expect(old_text, ctx) returning
the list of gfx1200 texts the instruction should lower to, or None if the instruction is not its
business; modules are asked in name order and alu.py last. ctx.tmp is the first spare VGPR.
Usage: compare_rdna4.py [-v]     (run from the repository root)"""
import glob, importlib, os, sys, collections, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
names = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rdna4_rules", "*.py")))
names = [n for n in names if n not in ("__init__", "common", "alu")] + ["alu"]
rules = [importlib.import_module(f"rdna4_rules.{n}") for n in names]
bad = collections.Counter(); ex = {}; ok = collections.Counter(); skipped = 0
for f in sorted(glob.glob("out/rdna4/oracle/*.txt")):
    h = os.path.basename(f)[:-4]
    new = open(f).read().split("\n")[:-1]
    old = open(f"out/oracle2/{h}.txt").read().split("\n")[:-1]
    tmp, status = open(f"out/rdna4/split/{h}.status").read().split("\n")
    ctx = types.SimpleNamespace(tmp=int(tmp), program=h)
    assert len(old) == len(new) == len(status), h
    for o, n, s in zip(old, new, status):
        if s == "0" or o.startswith("<"):
            skipped += 1; continue
        got = [x for x in n[8:-1].split(" | ") if x] if n.startswith("<multi:") else [n]
        for r in rules:
            want = r.expect(o, ctx)
            if want is not None: break
        k = o.split(" ")[0]
        if got == want: ok[r.__name__.split(".")[-1]] += 1
        else:
            bad[k] += 1
            ex.setdefault(k, f"{o}\n            got  {got}\n            want {want}")
print(f"{sum(ok.values())} lowered instructions read as expected {dict(ok)}, {sum(bad.values())} do not, {skipped} not lowered yet")
for k, n in bad.most_common(None if "-v" in sys.argv else 25): print(f"  {n:7} {ex[k]}")
sys.exit(1 if bad else 0)
