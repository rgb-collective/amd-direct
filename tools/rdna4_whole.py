#!/usr/bin/env python3
"""Has LLVM (gfx1200) decode every whole lowered program end to end (out/rdna4/bin/<hash>.bin,
code length in <hash>.len): no invalid encodings, and the last instruction is s_endpgm.
Usage: rdna4_whole.py   (ORACLE_THREADS=n, default 4)"""
import glob, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
MC = "/usr/bin/llvm-mc-21"
def one(path):
    n = int(open(path[:-4] + ".len").read())
    data = open(path, "rb").read()[: n * 4]
    r = subprocess.run([MC, "--disassemble", "-arch=amdgcn", "-mcpu=gfx1200"], input=" ".join(f"0x{b:02x}" for b in data), capture_output=True, text=True)
    insts = [l.strip() for l in r.stdout.splitlines() if l.strip() and not l.strip().startswith(".")]
    bad = len(re.findall(r"invalid instruction encoding", r.stderr))
    return os.path.basename(path)[:-4], len(insts), bad, insts[-1] if insts else ""
with ThreadPoolExecutor(int(os.environ.get("ORACLE_THREADS", "4"))) as p:
    res = list(p.map(one, sorted(glob.glob("out/rdna4/bin/*.bin"))))
bad = [r for r in res if r[2] or r[3] != "s_endpgm"]
print(f"{len(res)} whole programs, {sum(r[1] for r in res)} instructions decoded by LLVM for gfx1200; {len(bad)} programs with invalid encodings or a wrong ending")
for r in bad[:10]: print("  ", r)
sys.exit(1 if bad else 0)
