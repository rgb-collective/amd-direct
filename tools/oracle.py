#!/usr/bin/env python3
"""Decode every program in out/cs with llvm-mc as gfx1013 and keep, per program, one line per
instruction: byte offset, length, encoding hex, LLVM text. These are the oracle the Rust decoder
is checked against. Also prints the (format, opcode) -> mnemonic pairs seen.
Usage: oracle.py out/cs out/oracle"""
import glob, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor as Pool

MC = "/usr/bin/llvm-mc-21"
ENC = re.compile(r"^\s*(\S.*?)\s*;\s*encoding:\s*\[(.*)\]")

def one(path):
    data = open(path, "rb").read()
    r = subprocess.run([MC, "--disassemble", "--show-encoding", "-arch=amdgcn", "-mcpu=gfx1013"],
                       input=" ".join(f"0x{b:02x}" for b in data), capture_output=True, text=True)
    # llvm-mc skips 4 bytes per undecodable word and says where (column of its first byte).
    bad = sorted({(int(c) - 1) // 5 for c in re.findall(r":1:(\d+): warning: invalid instruction encoding", r.stderr)})
    lines, off = [], 0
    def skip_bad():
        nonlocal off
        while bad and bad[0] < off:
            bad.pop(0)  # inside an instruction LLVM did decode
        while bad and bad[0] == off:
            lines.append(f"{off}\t4\t{data[off:off + 4].hex()}\t<invalid>")
            bad.pop(0)
            off += 4
    for line in r.stdout.splitlines():
        m = ENC.match(line)
        if m:
            skip_bad()
            enc = bytes(int(x, 16) for x in m.group(2).split(","))
            lines.append(f"{off}\t{len(enc)}\t{enc.hex()}\t{m.group(1)}")
            off += len(enc)
    skip_bad()
    name = os.path.basename(path)[:-4]
    open(os.path.join(sys.argv[2], name + ".txt"), "w").write("\n".join(lines) + "\n")
    return len(lines)

if __name__ == "__main__":
  os.makedirs(sys.argv[2], exist_ok=True)
  with Pool(12) as p:
      n = sum(p.map(one, sorted(glob.glob(os.path.join(sys.argv[1], "*.bin")))))
  print(f"{n} instructions decoded")
