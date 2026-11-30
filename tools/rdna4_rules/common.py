"""Helpers shared by the rule modules."""
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
ren = dict(l.rstrip("\n").split("\t") for l in open(os.path.join(_ROOT, "out/rdna4/renames.tsv")))

def strip(m):
    """('v_add_f32', '_e32') from 'v_add_f32_e32'."""
    for s in ("_e32", "_e64", "_sdwa", "_dpp"):
        if m.endswith(s): return m[:-len(s)], s
    return m, ""

base = {strip(a)[0]: strip(b)[0] for a, b in ren.items()}
OUTMODS = ("clamp", "mul:2", "mul:4", "div:2")

def split_ops(text):
    """(mnemonic, [operands], 'output modifiers') of an LLVM instruction text."""
    mn, _, rest = text.partition(" "); words = rest.split(" "); mods = []
    while words and words[-1] in OUTMODS: mods.insert(0, words.pop())
    return mn, [o.strip() for o in " ".join(words).split(",")], " ".join(mods)

def rename_mn(mn):
    """The gfx1200 name of a gfx1013 mnemonic (suffix kept)."""
    b, suf = strip(mn)
    return base.get(b, b) + suf

def rename(text):
    mn, sp, rest = text.partition(" ")
    return rename_mn(mn) + sp + rest

def num(s): return int(s, 0)

def fmt_imm(v):
    """A 32-bit literal as LLVM prints it: small integers in decimal, the rest in hex."""
    if v <= 64: return str(v)
    if v >= 0xFFFFFFF0: return str(v - (1 << 32))
    return f"{v:#x}"
