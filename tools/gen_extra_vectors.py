#!/usr/bin/env python3
"""Writes src/isa/ops_extra_vectors.in and ops_extra_program.in, the test vectors of the
lowerings for instructions the corpus lacks (src/isa/ops_extra.rs: the f32 division helpers;
src/isa/rdna4/vflat.rs: global stores and atomics). For a spread of operands of each mnemonic:
the gfx1013 encoding of the instruction and the gfx1200 encoding of what the rule modules
(tools/rdna4_rules) say it lowers to, both assembled by LLVM. As a check on the rules
themselves, each side is also disassembled again and must print the text it was assembled from,
which is what the corpus comparison would see if a program used the instruction.
ops_extra_program.in is one small program that uses all three groups together (a correctly
rounded f32 division, its result stored and added atomically), for the whole-program entry point.
Usage: gen_extra_vectors.py     (run from the repository root)"""
import os, re, subprocess, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rdna4_rules import vdsflat, alu

MC = "/usr/bin/llvm-mc-21"

def assemble(lines, cpu):
    r = subprocess.run([MC, "-arch=amdgcn", f"-mcpu={cpu}", "--show-encoding"], input="\n".join(lines), capture_output=True, text=True)
    enc = re.findall(r"encoding: \[([^\]]*)\]", r.stdout)
    if r.stderr or len(enc) != len(lines): sys.exit(f"{cpu}: {r.stderr or 'missing output'}")
    return [[int(b, 16) for b in e.split(",")] for e in enc]

def disassemble(encs, cpu):
    r = subprocess.run([MC, "--disassemble", "-arch=amdgcn", f"-mcpu={cpu}"], input="\n".join(" ".join(f"0x{b:02x}" for b in e) for e in encs), capture_output=True, text=True)
    out = [" ".join(l.split()) for l in r.stdout.splitlines() if l.strip() and not l.strip().startswith(".")]
    if r.stderr or len(out) != len(encs): sys.exit(f"{cpu}: {r.stderr or 'missing output'}")
    return out

def division():
    # VOP3b: the SGPR destination. m0 and null change places on the target; the rest keep their numbers.
    for sdst in ("null", "m0", "vcc_lo", "vcc_hi", "s0", "s105", "ttmp0", "ttmp15", "exec_lo", "exec_hi"):
        yield f"v_div_scale_f32 v7, {sdst}, v3, v3, v6"
    yield "v_div_scale_f32 v0, null, v0, v0, v0"
    yield "v_div_scale_f32 v255, vcc_lo, v255, v255, v255"
    yield "v_div_scale_f32 v255, null, -v3, v3, -v6"
    yield "v_div_scale_f32 v1, null, -v3, -v4, -v5"
    yield "v_div_scale_f32 v0, null, 1.0, v3, 0x3f123456"
    yield "v_div_scale_f32 v0, m0, 0xaf123456, v3, 0xaf123456"
    yield "v_div_scale_f32 v0, null, v1, -4.0, 0"
    yield "v_div_scale_f32 v0, null, -1, 64, -16"
    yield "v_div_scale_f32 v0, null, null, exec_lo, vcc_hi"
    yield "v_div_scale_f32 v0, m0, m0, v1, null"
    yield "v_div_scale_f32 v0, vcc_lo, s1, v2, s1"
    yield "v_div_scale_f32 v0, s4, v1, s104, ttmp7"
    yield "v_div_scale_f32 v0, null, v1, v2, v3 clamp"
    yield "v_div_scale_f32 v0, null, v1, v2, v3 mul:2"
    yield "v_div_scale_f32 v0, null, v1, v2, v3 clamp div:2"
    for mn in ("v_div_fmas_f32", "v_div_fixup_f32"):
        yield f"{mn} v1, v2, v3, v4"
        yield f"{mn} v0, v0, v0, v0"
        yield f"{mn} v255, v255, v255, v255"
        yield f"{mn} v124, v125, v126, v127"
        yield f"{mn} v255, -v2, |v3|, -|v4|"
        yield f"{mn} v5, |v2|, -v3, |v4|"
        yield f"{mn} v1, v2, v3, v4 clamp"
        yield f"{mn} v1, v2, v3, v4 mul:2"
        yield f"{mn} v1, v2, v3, v4 mul:4"
        yield f"{mn} v1, -|v2|, -|v3|, -|v4| clamp div:2"
        yield f"{mn} v1, m0, null, v4"
        yield f"{mn} v1, null, v3, m0"
        yield f"{mn} v1, v2, m0, m0"
        # Scalar registers and literals share the constant bus: two distinct ones per
        # instruction on GFX10+, and v_div_fmas_f32's implicit VCC already takes one.
        if mn == "v_div_fixup_f32":
            yield f"{mn} v1, vcc_lo, v3, vcc_hi"
            yield f"{mn} v1, exec_lo, exec_hi, v4"
            yield f"{mn} v1, s0, v3, s105"
            yield f"{mn} v1, ttmp0, v3, ttmp15"
            yield f"{mn} v1, m0, 0x3f123456, v4"
        for s in ("vcc_lo", "vcc_hi", "exec_lo", "exec_hi", "s0", "s105", "ttmp0", "ttmp15"):
            yield f"{mn} v1, v2, {s}, v4"
        yield f"{mn} v1, s9, v3, s9"
        yield f"{mn} v1, 0.5, -1, 0x12345678 div:2"
        yield f"{mn} v1, 0xaf123456, v3, v4 clamp"
        yield f"{mn} v1, v2, 0x80000000, 0x80000000"
        yield f"{mn} v1, 0, 64, -16"
        yield f"{mn} v1, -|m0|, 1.0, -4.0"

BASES = ("s[6:7]", "s[0:1]", "s[104:105]", "vcc")
OFFSETS = ("", " offset:1", " offset:4", " offset:2047", " offset:-1", " offset:-2048")

def stores():
    for mn in ("global_store_dword", "global_store_byte"):
        for base in BASES:
            for off in OFFSETS:
                yield f"{mn} v4, v3, {base}{off}"
        yield f"{mn} v0, v255, s[2:3]"
        yield f"{mn} v255, v0, s[102:103] offset:2047"
        yield f"{mn} v124, v125, vcc offset:-2048"
        for off in OFFSETS:
            yield f"{mn} v[4:5], v3, off{off}"
        yield f"{mn} v[0:1], v255, off"
        yield f"{mn} v[254:255], v0, off offset:-2048"

def atomics():
    for op in ("add", "sub", "umin", "smin", "umax", "smax", "and", "or", "xor", "swap"):
        mn = f"global_atomic_{op}"
        yield f"{mn} v8, v7, v6, s[6:7] offset:4 glc"
        yield f"{mn} v7, v6, s[6:7] offset:4"
        for base in BASES:
            yield f"{mn} v0, v255, v254, {base} glc"
            yield f"{mn} v255, v0, v1, {base} offset:2047 glc"
            yield f"{mn} v124, v125, v126, {base} offset:-2048 glc"
            yield f"{mn} v255, v0, {base} offset:-1"
        yield f"{mn} v8, v[6:7], v6, off glc"
        yield f"{mn} v255, v[0:1], v0, off offset:2047 glc"
        yield f"{mn} v0, v[254:255], v255, off offset:-2048 glc"
        yield f"{mn} v[6:7], v6, off"
        yield f"{mn} v[254:255], v0, off offset:-1"

# a / b (v0 / v1) by scaling, a reciprocal refined with fused multiply-adds, and the two
# instructions that undo the scaling and patch the special cases; then the quotient is stored at
# s[6:7] + v7 and added to the next dword, whose previous value comes back in v8.
PROGRAM = [
    "v_div_scale_f32 v2, null, v1, v1, v0",
    "v_div_scale_f32 v3, vcc_lo, v0, v1, v0",
    "v_rcp_f32_e32 v4, v2",
    "v_fma_f32 v5, -v2, v4, 1.0",
    "v_fma_f32 v4, v5, v4, v4",
    "v_mul_f32_e32 v5, v3, v4",
    "v_fma_f32 v6, -v2, v5, v3",
    "v_fma_f32 v5, v6, v4, v5",
    "v_fma_f32 v2, -v2, v5, v3",
    "v_div_fmas_f32 v2, v2, v4, v5",
    "v_div_fixup_f32 v0, v2, v1, v0",
    "global_store_dword v7, v0, s[6:7]",
    "global_atomic_add v8, v7, v0, s[6:7] offset:4 glc",
    "s_endpgm",
]

texts = [*division(), *stores(), *atomics()]
assert len(set(texts)) == len(texts)
# The spare VGPRs the test lowers with (none of these lowerings uses one).
ctx = types.SimpleNamespace(tmp=100, program="")

def both(texts):
    """(gfx1200 texts, gfx1013 encodings, gfx1200 encodings) of gfx1013 texts."""
    new = []
    for t in texts:
        e = vdsflat.expect(t, ctx)
        if e is None: e = alu.expect(t, ctx)
        assert e and len(e) == 1, (t, e)
        new.append(e[0])
    old_enc, new_enc = assemble(texts, "gfx1013"), assemble(new, "gfx1200")
    for cpu, want, enc in (("gfx1013", texts, old_enc), ("gfx1200", new, new_enc)):
        for w, g in zip(want, disassemble(enc, cpu)):
            if w != g: sys.exit(f"{cpu} prints '{g}' for '{w}'")
    return new, old_enc, new_enc

hexs = lambda b: "[" + ", ".join(f"0x{x:02x}" for x in b) + "]"
new, old_enc, new_enc = both(PROGRAM)
with open("src/isa/ops_extra_program.in", "w") as f:
    f.write("// Generated by tools/gen_extra_vectors.py; do not edit.\n")
    for t, n in zip(PROGRAM, new): f.write(f"// {t}\n//   -> {n}\n")
    f.write(f"(\n    &{hexs(sum(old_enc, []))},\n    &{hexs(sum(new_enc, []))},\n)\n")
new, old_enc, new_enc = both(texts)
with open("src/isa/ops_extra_vectors.in", "w") as f:
    f.write("// Generated by tools/gen_extra_vectors.py; do not edit.\n[\n")
    for t, n, a, b in zip(texts, new, old_enc, new_enc):
        f.write(f'    // -> {n}\n    ("{t}", &{hexs(a)}, &{hexs(b)}),\n')
    f.write("]\n")
print(len(texts), "vectors")
