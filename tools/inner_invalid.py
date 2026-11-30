#!/usr/bin/env python3
"""Words that even gfx1013 cannot decode, but only those before a program's last s_endpgm
(after it, Kyty's recorded code carries padding and data). Usage: inner_invalid.py out/cs"""
import collections, glob, os, re, subprocess, sys
MC = "/usr/bin/llvm-mc-21"
WARN = re.compile(r":1:(\d+): warning: invalid instruction encoding")
found = collections.Counter()
progs = 0
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*.bin"))):
    data = open(path, "rb").read()
    words = [data[i:i + 4] for i in range(0, len(data) - 3, 4)]
    text = " ".join(f"0x{b:02x}" for b in data[: len(words) * 4])  # one line: llvm-mc decodes per line
    r = subprocess.run([MC, "--disassemble", "-arch=amdgcn", "-mcpu=gfx1013"], input=text, capture_output=True, text=True)
    ends = [i for i, w in enumerate(words) if w == b"\x00\x00\x81\xbf"]
    if not ends:
        continue
    last = ends[-1]
    bad = [(int(m.group(1)) - 1) // 5 // 4 for m in WARN.finditer(r.stderr)]
    inner = [i for i in bad if i < last]
    if inner:
        progs += 1
        for i in inner:
            found[words[i][::-1].hex()] += 1
print(f"programs with undecodable words before their last s_endpgm: {progs}")
for w, n in found.most_common(15):
    print(f"  0x{w}  x{n}")
