"""Expected gfx1200 text for the image instructions (src/isa/rdna4/vimage.rs).

What an image instruction means on the PS5 and how GFX12 writes the same thing:
- The address is a list of components in a fixed order: offset, compare value, coordinates, then
  LOD or mip level. gfx1013 prints consecutive registers as a range and scattered ones (NSA) as a
  list; gfx1200 always prints a list, one register per component (a sampling instruction with
  more than four components would print the rest as a range; none of the instructions here has
  more than four).
- A BVH lookup reads node pointer (two registers for bvh64), ray extent, origin xyz, direction xyz
  and inverse direction xyz. gfx1200 takes five operands: the node pointer, the extent, and three
  ranges of three registers. A vector that is not in consecutive registers is copied to the next
  free spare VGPRs.
- glc on an atomic means "return the previous value": th:TH_ATOMIC_RETURN. An atomic has device
  scope on GFX10 without saying so; GFX12 has to say it. glc on a load or store asks for wider
  coherence than the default, at most device scope.
- unorm is only meaningful with a sampler; the instructions without one cannot carry it on GFX12.
- Eight atomics are renamed (add, sub, inc, dec, and the signed and unsigned min and max).
"""
import re

RENAMES = {
    "image_atomic_add": "image_atomic_add_uint", "image_atomic_sub": "image_atomic_sub_uint",
    "image_atomic_smin": "image_atomic_min_int", "image_atomic_umin": "image_atomic_min_uint",
    "image_atomic_smax": "image_atomic_max_int", "image_atomic_umax": "image_atomic_max_uint",
    "image_atomic_inc": "image_atomic_inc_uint", "image_atomic_dec": "image_atomic_dec_uint",
}
# Address words in front of the coordinates, and whether a LOD/mip follows them.
SAMPLING = {
    "image_sample": (0, 0), "image_sample_l": (0, 1), "image_sample_lz": (0, 0), "image_sample_c_lz": (1, 0),
    "image_gather4_l": (0, 1), "image_gather4_lz": (0, 0), "image_gather4_lz_o": (1, 0),
}
COORDS = {"1D": 1, "2D": 2, "3D": 3, "CUBE": 3, "1D_ARRAY": 2, "2D_ARRAY": 3}
LINE = re.compile(r"(image_\w+)\s+(v\d+|v\[\d+:\d+\]), (\[[^\]]*\]|v\d+|v\[\d+:\d+\]), (s\[\d+:\d+\])(?:, (s\[\d+:\d+\]))?(.*)$")

def regs(text):
    """Register numbers of 'v3', 'v[3:5]' or '[v3, v9, v4]'."""
    if text.startswith("["): return [int(x.strip()[1:]) for x in text[1:-1].split(",")]
    m = re.fullmatch(r"v\[(\d+):(\d+)\]", text)
    if m: return list(range(int(m.group(1)), int(m.group(2)) + 1))
    return [int(text[1:])]

def span(first, n):
    return f"v{first}" if n == 1 else f"v[{first}:{first + n - 1}]"

class Spare:
    """Copies scattered registers to the spare VGPRs, in the order they are asked for."""
    def __init__(self, tmp): self.next = tmp; self.movs = []
    def run(self, rs):
        if all(b == a + 1 for a, b in zip(rs, rs[1:])): return span(rs[0], len(rs))
        base = self.next; self.next += len(rs)
        self.movs += [f"v_mov_b32_e32 v{base + k}, v{r}" for k, r in enumerate(rs)]
        return span(base, len(rs))

def expect(o, ctx):
    m = LINE.match(o)
    if not m: return None
    mn, vdata, addr, rsrc, samp, tail = m.groups()
    mods = tail.split()
    a = regs(addr)
    spare = Spare(ctx.tmp)
    if "bvh" in mn:
        node = 2 if mn == "image_bvh64_intersect_ray" else 1
        assert len(a) == node + 10 and not mods, o
        parts, at = [], 0
        for n in (node, 1, 3, 3, 3):
            parts.append(spare.run(a[at:at + n])); at += n
        return spare.movs + [f"{mn} {vdata}, [{', '.join(parts)}], {rsrc}"]
    flag = lambda name: name in mods
    dim = next(x for x in mods if x.startswith("dim:"))
    dmask = next(x for x in mods if x.startswith("dmask:"))
    sampling = mn in SAMPLING
    # The address has the size the instruction's meaning gives it.
    if mn == "image_get_resinfo": want = 1
    else:
        extra, lod = SAMPLING[mn] if sampling else (0, int(mn.endswith("_mip")))
        n = COORDS[dim[len("dim:SQ_RSRC_IMG_"):]] + lod
        want = extra + ((n + 1) // 2 if flag("a16") else n)
    assert len(a) == want <= 4, o
    parts = [f"v{r}" for r in a]
    addr12 = parts[0] if len(parts) == 1 else "[" + ", ".join(parts) + "]"
    out = f"{RENAMES.get(mn, mn)} {vdata}, {addr12}, {rsrc}" + (f", {samp}" if samp else "") + f" {dmask} {dim}"
    if sampling and flag("unorm"): out += " unorm"
    if "atomic" in mn: out += (" th:TH_ATOMIC_RETURN" if flag("glc") else "") + " scope:SCOPE_DEV"
    elif flag("glc"): out += " scope:SCOPE_DEV"
    for name in ("r128", "a16", "tfe", "lwe", "d16"):
        if flag(name): out += " " + name
    return spare.movs + [out]
