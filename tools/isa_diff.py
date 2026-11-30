#!/usr/bin/env python3
"""Decode every extracted GTA VI compute program as gfx1013 (the closest LLVM target to the PS5's
GPU) and check, per distinct mnemonic, whether desktop RDNA2 (gfx1036, the Raphael iGPU) decodes
the same bytes to the same instruction. Usage: isa_diff.py out/cs out/isa_diff.tsv"""
import collections, glob, os, re, subprocess, sys

MC = "/usr/bin/llvm-mc-21"
TARGET = sys.argv[3] if len(sys.argv) > 3 else "gfx1036"
ENC = re.compile(r"^\s*(\S.*?)\s*;\s*encoding:\s*\[(.*)\]")

def hexwords(data):
    return " ".join(f"0x{b:02x}" for b in data)

def decode(cpu, data):
    r = subprocess.run([MC, "--disassemble", "--show-encoding", "-arch=amdgcn", f"-mcpu={cpu}"],
                       input=hexwords(data), capture_output=True, text=True)
    out = []
    for line in r.stdout.splitlines():
        m = ENC.match(line)
        if m:
            out.append((m.group(1), bytes(int(x, 16) for x in m.group(2).split(","))))
    return out, r.stderr.count("invalid instruction encoding")

def main(src, dst):
    per_mn = collections.defaultdict(lambda: [0, set(), {}])   # count, shaders, samples
    shaders = sorted(glob.glob(os.path.join(src, "*.bin")))
    total_insts = 0
    ref_invalid = 0
    for path in shaders:
        data = open(path, "rb").read()
        insts, bad = decode("gfx1013", data)
        # Stop at the last s_endpgm: Kyty's recorded code can carry trailing words.
        last = max((i for i, (t, _) in enumerate(insts) if t.startswith("s_endpgm")), default=len(insts) - 1)
        insts = insts[: last + 1]
        ref_invalid += bad
        total_insts += len(insts)
        name = os.path.basename(path)[:-4]
        for text, enc in insts:
            mn = text.split()[0]
            e = per_mn[mn]
            e[0] += 1
            e[1].add(name)
            if len(e[2]) < 6:
                e[2].setdefault(enc, text)
    rows = []
    for mn, (count, users, samples) in per_mn.items():
        verdict = "same"
        detail = ""
        for enc, text in samples.items():
            got, bad = decode(TARGET, enc)
            if bad or not got:
                verdict, detail = "invalid on " + TARGET, text
                break
            if got[0][0] != text:
                verdict, detail = "decodes differently", f"{text}  ->  {got[0][0]}"
                break
        rows.append((verdict, mn, count, len(users), detail))
    rows.sort(key=lambda r: (r[0] == "same", -r[3]))
    with open(dst, "w") as f:
        f.write("verdict\tmnemonic\tinstances\tshaders\texample\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    affected = set()
    for verdict, mn, *_ in rows:
        if verdict != "same":
            affected |= per_mn[mn][1]
    print(f"{len(shaders)} programs, {total_insts} instructions, {len(per_mn)} distinct mnemonics")
    print(f"gfx1013 reference decode: {ref_invalid} undecodable words (trailing data included)")
    for r in rows:
        if r[0] != "same":
            print(f"  {r[0]:22} {r[1]:28} {r[2]:7} uses in {r[3]:4} programs   e.g. {r[4]}")
    print(f"programs needing at least one changed instruction on desktop RDNA2: {len(affected)} of {len(shaders)}")

main(*sys.argv[1:3])
