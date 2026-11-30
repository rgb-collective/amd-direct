#!/usr/bin/env python3
"""Byte check for the RDNA 4 lowering of the memory formats. compare_rdna4.py reads the lowered
dwords back through LLVM's gfx1200 decoder, and the decoder ignores bits its instruction
definitions leave undefined (VIMAGE has no unorm at bit 13 of dword 0, no tfe at bit 3 and no lwe
at bit 8 of dword 1; a stray bit there decodes to the same text). This assembles the gfx1200 text
of every lowered instruction again and requires LLVM's bytes to equal the lowering's, which also
pins the undefined bits to zero.
Run after tools/rdna4_check.sh, from the repository root.
Usage: rdna4_roundtrip.py [mnemonic prefix of the PS5 instruction, default image_]"""
import glob, os, re, subprocess, sys

MC = "/usr/bin/llvm-mc-21"
MARK = "0xfe 0x03 0x80 0xbf"
prefix = sys.argv[1] if len(sys.argv) > 1 else "image_"

pairs = {}  # (gfx1200 texts, lowered bytes) -> a PS5 instruction that produced them
for f in sorted(glob.glob("out/rdna4/oracle/*.txt")):
    h = os.path.basename(f)[:-4]
    new = open(f).read().split("\n")[:-1]
    old = open(f"out/oracle2/{h}.txt").read().split("\n")[:-1]
    groups = [g.strip() for g in (open(f"out/rdna4/split/{h}.hex").read() + " ").split(MARK + " ")][:-1]
    assert len(groups) == len(old) == len(new), h
    for o, n, g in zip(old, new, groups):
        if not o.startswith(prefix) or not g:
            continue
        parts = tuple(x for x in n[8:-1].split(" | ") if x) if n.startswith("<multi:") else (n,)
        pairs.setdefault((parts, g), o)

src = "".join(t + "\n" for parts, _ in pairs for t in parts)
r = subprocess.run(["nice", "-n", "19", MC, "-arch=amdgcn", "-mcpu=gfx1200", "--show-encoding"], input=src, capture_output=True, text=True)
enc = re.findall(r"encoding: \[([^\]]*)\]", r.stdout)
if r.stderr.strip() or len(enc) != sum(len(parts) for parts, _ in pairs):
    print("LLVM does not assemble its own text for some instructions:\n" + r.stderr[:2000])
    sys.exit(1)
bad, k = 0, 0
for (parts, g), o in pairs.items():
    llvm = " ".join(b for e in enc[k:k + len(parts)] for b in e.split(","))
    k += len(parts)
    if llvm != g:
        bad += 1
        if bad <= 10:
            print(f"  {o}\n      text {' | '.join(parts)}\n      LLVM {llvm}\n      ours {g}")
print(f"{len(pairs)} distinct lowered {prefix}* forms assembled by LLVM, {bad} differ in bytes")
sys.exit(1 if bad else 0)
