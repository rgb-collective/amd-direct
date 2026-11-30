#!/usr/bin/env python3
"""Static rewrite of a PS5 (gfx10.1-class) compute program so desktop RDNA2 (gfx1036) can run it.

The only instructions in GTA VI's compute corpus that desktop RDNA2 lacks are the unfused f32
multiply-adds: v_mad_f32, v_mac_f32 (e32/e64), v_madmk_f32, v_madak_f32 (see isa_diff.py).
Each one is replaced and every branch offset is fixed up for the new layout:
  --mode muladd : v_mul_f32 tmp + v_add_f32 (bit-exact with the PS5 and with Kyty's SPIR-V,
                  which emits OpFMul + OpFAdd with NoContraction); needs one spare VGPR.
  --mode fma    : v_fma_f32 (one rounding instead of two; not bit-exact).
Usage: rewrite_mad.py in.bin out.bin [--mode muladd|fma]   Prints the spare VGPR it used."""
import re, subprocess, sys

MC = "/usr/bin/llvm-mc-21"
ENC = re.compile(r"^\s*(\S.*?)\s*;\s*encoding:\s*\[(.*)\]")
MADS = ("v_mad_f32", "v_mac_f32_e32", "v_mac_f32_e64", "v_madmk_f32", "v_madak_f32")
BRANCH = re.compile(r"^s_(branch|cbranch_\w+)\b")
OUTMODS = ("clamp", "mul:2", "mul:4", "div:2")


def disasm(data, cpu):
    hexs = " ".join(f"0x{b:02x}" for b in data)
    r = subprocess.run([MC, "--disassemble", "--show-encoding", "-arch=amdgcn", f"-mcpu={cpu}"],
                       input=hexs, capture_output=True, text=True)
    out = []
    for line in r.stdout.splitlines():
        m = ENC.match(line)
        if m:
            out.append((m.group(1), bytes(int(x, 16) for x in m.group(2).split(","))))
    return out


def assemble(lines, cpu="gfx1036"):
    r = subprocess.run([MC, "-arch=amdgcn", f"-mcpu={cpu}", "-mattr=+wavefrontsize64", "--show-encoding"],
                       input="\n".join(lines) + "\n", capture_output=True, text=True)
    if r.returncode != 0 or "error" in r.stderr:
        raise SystemExit(f"assembling {lines}: {r.stderr}")
    encs = [bytes(int(x, 16) for x in m.group(2).split(",")) for m in map(ENC.match, r.stdout.splitlines()) if m]
    if len(encs) != len(lines):
        raise SystemExit(f"assembled {len(encs)} of {lines}")
    return encs


def split_ops(text):
    mn, _, rest = text.partition(" ")
    words = rest.split(" ")
    mods = []
    while words and words[-1] in OUTMODS:
        mods.insert(0, words.pop())
    ops = [o.strip() for o in " ".join(words).split(",")]
    return mn, ops, " ".join(mods)


def rewrite(text, tmp, mode):
    mn, ops, mods = split_ops(text)
    if mn == "v_mad_f32":
        d, a, b, c = ops
    elif mn in ("v_mac_f32_e32", "v_mac_f32_e64"):
        d, a, b = ops
        c = d
    elif mn == "v_madmk_f32":
        d, a, k, c = ops
        b = k
    elif mn == "v_madak_f32":
        d, a, b, c = ops
    else:
        raise ValueError(text)
    if mode == "fma":
        return [f"v_fma_f32 {d}, {a}, {b}, {c} {mods}".strip()]
    return [f"v_mul_f32_e64 v{tmp}, {a}, {b}", f"v_add_f32_e64 {d}, v{tmp}, {c} {mods}".strip()]


def max_vgpr(insts):
    hi = 0
    for text, _ in insts:
        for m in re.finditer(r"\bv\[(\d+):(\d+)\]|\bv(\d+)\b", text):
            hi = max(hi, int(m.group(2) or m.group(3)))
    return hi


def main():
    src, dst = sys.argv[1], sys.argv[2]
    mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "muladd"
    insts = disasm(open(src, "rb").read(), "gfx1013")
    last = max(i for i, (t, _) in enumerate(insts) if t.startswith("s_endpgm"))
    insts = insts[: last + 1]
    tmp = max_vgpr(insts) + 1
    old_off, off = [], 0
    for _, enc in insts:
        old_off.append(off)
        off += len(enc)
    old_index = {o: i for i, o in enumerate(old_off)}
    old_index[off] = len(insts)
    pieces, replaced = [], 0
    for text, enc in insts:
        mn = text.split(" ")[0]
        if mn in MADS:
            lines = rewrite(text, tmp, mode)
            pieces.append(("code", b"".join(assemble(lines)), text))
            replaced += 1
        elif BRANCH.match(text):
            simm = int.from_bytes(enc[0:2], "little", signed=True)
            pieces.append(("branch", enc, simm))
        else:
            pieces.append(("code", enc, text))
    new_off, off = [], 0
    for kind, enc, _ in pieces:
        new_off.append(off)
        off += len(enc)
    new_off.append(off)
    out = bytearray()
    for i, (kind, enc, extra) in enumerate(pieces):
        if kind == "branch":
            target = old_index[old_off[i] + 4 + extra * 4]
            simm = (new_off[target] - (new_off[i] + 4)) // 4
            enc = simm.to_bytes(2, "little", signed=True) + enc[2:]
        out += enc
    # Pad so instruction prefetch past s_endpgm reads s_code_end, as LLVM does.
    out += bytes.fromhex("0000 9fbf".replace(" ", "")) * 16
    open(dst, "wb").write(out)
    print(f"{replaced} multiply-adds rewritten ({mode}), spare vgpr v{tmp}, {len(insts)} -> "
          f"{len(insts) + (replaced if mode == 'muladd' else 0)} instructions, {old_off[-1] + len(insts[-1][1])} -> {new_off[-1]} bytes")


main()
