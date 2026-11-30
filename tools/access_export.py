#!/usr/bin/env python3
"""Exports the plan file for the dispatch capture hook (docs/dispatch-capture.md) from the
per-program access plans that `amd-direct isa-access` writes to out/access/<hash>.txt.
First-version scope: only programs whose tables and descriptors are all at constant places, that
use only buffers, and that address no memory from vector registers.
Usage: access_export.py [out/access] [out/capture_plans.txt]"""
import glob, os, re, sys, collections
src = sys.argv[1] if len(sys.argv) > 1 else "out/access"
dst = sys.argv[2] if len(sys.argv) > 2 else "out/capture_plans.txt"
T_UD = re.compile(r"^  T(\d+) @ ud\[(\d+)\] = .*window \[(0x[0-9a-f]+), (0x[0-9a-f]+)\)")
T_T = re.compile(r"^  T(\d+) @ T(\d+)\+(0x[0-9a-f]+) = .*window \[(0x[0-9a-f]+), (0x[0-9a-f]+)\)")
D_T = re.compile(r"^  D(\d+) V# @ T(\d+)\+(0x[0-9a-f]+) = .*\s(read\+write|read|write)\s*$")
D_UD = re.compile(r"^  D(\d+) V# @ ud\[(\d+)\] = .*\s(read\+write|read|write)\s*$")
D_CODE = re.compile(r"^  D(\d+) V# @ built:code")
ACC = {"read": "r", "write": "w", "read+write": "rw"}
why = collections.Counter(); out = []; kept = 0
for f in sorted(glob.glob(os.path.join(src, "*.txt"))):
    h = os.path.basename(f)[:-4]
    lines = open(f).read().split("\n")
    section = ""; plan = []; reject = None
    for l in lines:
        if l and not l.startswith(" "):
            section = l.split(":")[0] if l.endswith(":") or ":" in l else section
            if l.startswith("program ") or l.startswith("dispatch "): continue
            continue
        if not l.strip(): continue
        if section.startswith("tables"):
            m = T_UD.match(l)
            if m: plan.append(f"T {m.group(1)} U {m.group(2)} {m.group(3)} {m.group(4)}"); continue
            m = T_T.match(l)
            if m: plan.append(f"T {m.group(1)} T {m.group(2)} {m.group(3)} {m.group(4)} {m.group(5)}"); continue
            if l.startswith("  T"): reject = "table form"
        elif section.startswith("descriptors"):
            if not l.startswith("  D"): continue
            if "NOT STATIC" in l: reject = "descriptor not static"; continue
            m = D_T.match(l)
            if m: plan.append(f"V {m.group(1)} T {m.group(2)} {m.group(3)} {ACC[m.group(4)]}"); continue
            m = D_UD.match(l)
            if m: plan.append(f"V {m.group(1)} U {m.group(2)} {ACC[m.group(3)]}"); continue
            if D_CODE.match(l): continue  # the program's own constant table, part of the code blob
            reject = "image or sampler" if (" T# " in l or " S# " in l) else "descriptor form"
        elif section.startswith("global"):
            reject = "memory addressed from vector registers"
        elif section.startswith("not static") or section.startswith("beyond a static plan"):
            reject = reject or "not static"
    if reject:
        why[reject] += 1; continue
    kept += 1
    tables = [p for p in plan if p.startswith("T")]; bufs = [p for p in plan if p.startswith("V")]
    out.append(f"P {h}\n" + "\n".join(tables + bufs) + ("\n" if plan else "") + "E\n")
open(dst, "w").write("# dispatch capture plans, see docs/dispatch-capture.md\n" + "".join(out))
print(f"{kept} programs exported to {dst}")
for k, n in why.most_common(): print(f"  {n:5} left out: {k}")
