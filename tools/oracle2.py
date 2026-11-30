#!/usr/bin/env python3
"""Second oracle: the Rust decoder splits each program into instructions (out/split/<hash>.hex,
one line of hex bytes with an `s_nop 0x3fe` marker after every instruction). LLVM decodes the
line; between two markers it must find exactly one instruction. Output out/oracle2/<hash>.txt:
one line per instruction, LLVM's text or <invalid> / <multi: ...>.
Usage: oracle2.py out/split out/oracle2 [cpu, default gfx1013]   (ORACLE_THREADS=n, default 12; the output directory is emptied first)"""
import glob, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

MC = "/usr/bin/llvm-mc-21"
MARK = "s_nop 0x3fe"
CPU = sys.argv[3] if len(sys.argv) > 3 else "gfx1013"

def one(path):
    text = open(path).read()
    r = subprocess.run([MC, "--disassemble", "-arch=amdgcn", f"-mcpu={CPU}"], input=text, capture_output=True, text=True)
    bad_cols = sorted(int(c) for c in re.findall(r":1:(\d+): warning: invalid instruction encoding", r.stderr))
    # Marker positions (in columns) tell which group a warning belongs to.
    toks = text.split(" ")
    marker_cols, col, i = [], 1, 0
    while i < len(toks):
        if toks[i:i + 4] == ["0xfe", "0x03", "0x80", "0xbf"]:
            marker_cols.append(col)
            col += 20
            i += 4
        else:
            col += len(toks[i]) + 1
            i += 1
    insts = [l.strip() for l in r.stdout.splitlines() if l.strip() and not l.strip().startswith(".")]
    groups, cur = [], []
    for t in insts:
        if t == MARK:
            groups.append(cur)
            cur = []
        else:
            cur.append(t)
    out = []
    import bisect
    bad_groups = {bisect.bisect_left(marker_cols, c) for c in bad_cols}
    for g, items in enumerate(groups):
        if g in bad_groups:
            out.append("<invalid>")
        elif len(items) == 1:
            out.append(items[0])
        else:
            out.append("<multi: " + " | ".join(items) + ">")
    name = os.path.basename(path)[:-4]
    open(os.path.join(sys.argv[2], name + ".txt"), "w").write("\n".join(out) + "\n")
    return len(out)

if __name__ == "__main__":
    import shutil
    shutil.rmtree(sys.argv[2], ignore_errors=True)
    os.makedirs(sys.argv[2], exist_ok=True)
    with ThreadPoolExecutor(int(os.environ.get("ORACLE_THREADS", "12"))) as p:
        n = sum(p.map(one, sorted(glob.glob(os.path.join(sys.argv[1], "*.hex")))))
    print(f"{n} instructions checked by LLVM")
