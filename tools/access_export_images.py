#!/usr/bin/env python3
"""Exports capture plans (docs/dispatch-capture.md) for programs that use images, from the
per-program access plans that `amd-direct isa-access` writes to out/access/<hash>.txt.

Scope: programs whose tables and descriptors (V#, T#, S#) are all at constant places and that
address no memory from vector registers. Next to the T and V lines of tools/access_export.py a
block carries

  X <id> T <table> <offset> <r|w|rw|q> <dim> <lz|lod>   image whose T# (8 dwords) is at table + offset
  X <id> U <word> <r|w|rw|q> <dim> <lz|lod>             image whose T# is user-data words word..word+7
  S <id> B <buffer> <offset>                            sampler whose S# (4 dwords) is at byte <offset>
                                                        of the buffer with that V line
  S <id> T <table> <offset> / S <id> U <word>           sampler in a table / in the user data

(I is taken: it is the index line of programs with scalar-indexed descriptors.)

Which programs are exported is chosen with --set:
  first    writes only 2D images from a 2D thread grid (the default)
  writers  every such program that writes an image
  images   every such program that uses an image or a sampler
  buffers  the buffer-only programs: the same file tools/access_export.py writes
--only <file> keeps the hashes listed in a file (first word of each line), in that order.

Usage: access_export_images.py [--set S] [--only FILE] [out/access] [out/capture_plans_images.txt]"""
import collections, glob, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

args = sys.argv[1:]
chosen, only = "first", None
while args and args[0].startswith("--"):
    if args[0] == "--set": chosen = args[1]
    elif args[0] == "--only": only = args[1]
    else: sys.exit(__doc__)
    args = args[2:]
if chosen not in ("first", "writers", "images", "buffers"): sys.exit(__doc__)
src = args[0] if args else "out/access"
dst = args[1] if len(args) > 1 else ("out/capture_plans.txt" if chosen == "buffers" else "out/capture_plans_images.txt")

T_UD = re.compile(r"^  T(\d+) @ ud\[(\d+)\] = .*window \[(0x[0-9a-f]+), (0x[0-9a-f]+)\)")
T_T = re.compile(r"^  T(\d+) @ T(\d+)\+(0x[0-9a-f]+) = .*window \[(0x[0-9a-f]+), (0x[0-9a-f]+)\)")
ACCESS = r"\s(read\+write|read|write)\s*$"
D_T = re.compile(r"^  D(\d+) (V#|T#|S#) @ T(\d+)\+(0x[0-9a-f]+) = .*" + ACCESS)
D_UD = re.compile(r"^  D(\d+) (V#|T#|S#) @ ud\[(\d+)\] = .*" + ACCESS)
D_BUF = re.compile(r"^  D(\d+) S# @ D(\d+):(0x[0-9a-f]+) = .*" + ACCESS)
D_CODE = re.compile(r"^  D(\d+) V# @ built:code")
ACC = {"read": "r", "write": "w", "read+write": "rw"}
def level_zero(name):
    """Whether an image instruction addresses level zero of the view. Anything not listed here is
    taken to reach any level: it has a level operand, a bias, gradients, or the implicit level."""
    return (name in ("image_load", "image_store", "image_get_resinfo") or name.startswith("image_atomic_")
            or name.endswith("_lz") or name.endswith("_lz_o"))


def export(path, images):
    """One program's plan lines, or the reason it is left out."""
    lines = open(path).read().split("\n")
    section = ""; tables = []; bufs = []; imgs = []; smps = []; reject = None
    for l in lines:
        if l and not l.startswith(" "):
            section = l.split(":")[0] if l.endswith(":") or ":" in l else section
            continue
        if not l.strip(): continue
        if section.startswith("tables"):
            m = T_UD.match(l)
            if m: tables.append(f"T {m.group(1)} U {m.group(2)} {m.group(3)} {m.group(4)}"); continue
            m = T_T.match(l)
            if m: tables.append(f"T {m.group(1)} T {m.group(2)} {m.group(3)} {m.group(4)} {m.group(5)}"); continue
            if l.startswith("  T"): reject = "table form"
        elif section.startswith("descriptors"):
            if not l.startswith("  D"): continue
            if "NOT STATIC" in l: reject = "descriptor not static"; continue
            m = D_T.match(l)
            if m and m.group(2) == "V#":
                bufs.append(f"V {m.group(1)} T {m.group(3)} {m.group(4)} {ACC[m.group(5)]}"); continue
            m2 = D_UD.match(l)
            if m2 and m2.group(2) == "V#":
                bufs.append(f"V {m2.group(1)} U {m2.group(3)} {ACC[m2.group(4)]}"); continue
            if D_CODE.match(l): continue  # the program's own constant table, part of the code blob
            if not images or not (" T# " in l or " S# " in l):
                reject = "image or sampler" if (" T# " in l or " S# " in l) else "descriptor form"; continue
            if m and m.group(2) == "T#":
                imgs.append(dict(id=m.group(1), place=f"T {m.group(3)} {m.group(4)}", acc=ACC[m.group(5)])); continue
            if m2 and m2.group(2) == "T#" and int(m2.group(3)) + 7 < 16:
                imgs.append(dict(id=m2.group(1), place=f"U {m2.group(3)}", acc=ACC[m2.group(4)])); continue
            if m and m.group(2) == "S#":
                smps.append(f"S {m.group(1)} T {m.group(3)} {m.group(4)}"); continue
            if m2 and m2.group(2) == "S#":
                smps.append(f"S {m2.group(1)} U {m2.group(3)}"); continue
            m = D_BUF.match(l)
            if m: smps.append(f"S {m.group(1)} B {m.group(2)} {m.group(3)}"); continue
            reject = "image or sampler form"
        elif section.startswith("global"):
            reject = "memory addressed from vector registers"
        elif section.startswith("not static") or section.startswith("beyond a static plan"):
            reject = reject or "not static"
    if reject: return None, reject
    known = {b.split()[1] for b in bufs}
    if any(s.split()[2] == "B" and s.split()[3] not in known for s in smps):
        return None, "sampler in a buffer without a plan line"
    return (tables, bufs, imgs, smps), None


def image_lines(p, imgs):
    """X lines with the dim: and level-of-detail class of the sites that use each T#."""
    out = []
    for d in imgs:
        info = p.descs[int(d["id"])]
        dims = sorted(info["dims"])
        dim = dims[0] if len(dims) == 1 else "mixed"
        uses = info["ops"]   # image instructions by mnemonic, from the sites that use this T#
        acc = d["acc"]
        if uses and set(uses) <= {"image_get_resinfo"}: acc = "q"   # only its size is asked for: no texels needed
        lod = "lz" if all(level_zero(u) for u in uses) else "lod"
        dm = "/".join(f"{x:#x}" for x in sorted(info["dmasks"]))
        note = ", ".join(f"{k[6:]} x{n}" for k, n in sorted(uses.items()))
        out.append(f"X {d['id']} {d['place']} {acc} {dim} {lod}".ljust(32) + f"# {note}; dmask {dm}")
    return out


def main():
    why = collections.Counter(); blocks = {}
    census = None
    if chosen != "buffers":
        import image_census
        census = image_census
    for f in sorted(glob.glob(os.path.join(src, "*.txt"))):
        h = os.path.basename(f)[:-4]
        plan, reject = export(f, chosen != "buffers")
        if reject:
            why[reject] += 1; continue
        tables, bufs, imgs, smps = plan
        if chosen == "buffers":
            lines = tables + bufs
            blocks[h] = f"P {h}\n" + "\n".join(lines) + ("\n" if lines else "") + "E\n"
            continue
        if not imgs and not smps:
            why["no image or sampler"] += 1; continue
        p = census.Program(f)
        need = census.classify(p)
        if chosen in ("first", "writers") and not p.stores:
            why["writes no image"] += 1; continue
        if chosen == "first" and need:
            why[" + ".join(need)] += 1; continue
        if "unresolved" in need or "store-unreached" in need:
            why[" + ".join(need)] += 1; continue
        stores = " ".join(sorted({f"{x[1][6:]}:{x[2]}:{x[3]:#x}" for x in p.stores})) or "none"
        head = (f"# {h}: wave{p.wave}, {p.insts} instructions, threads {'x'.join(map(str, p.threads))}, "
                f"sample groups {'x'.join(map(str, p.groups))}; image writes: {stores}"
                + (f"; implicit level of detail at {p.implicit_lod} sampling sites" if p.implicit_lod else "") + "\n")
        lines = tables + bufs + image_lines(p, imgs) + smps
        blocks[h] = head + f"P {h}\n" + "\n".join(lines) + "\nE\n"
    order = sorted(blocks)
    if only:
        want = [l.split()[0] for l in open(only) if l.strip() and not l.startswith("#")]
        missing = [h for h in want if h not in blocks]
        order = [h for h in want if h in blocks]
        for h in missing: print(f"  not exportable in this set: {h}")
    head = "# dispatch capture plans, see docs/dispatch-capture.md\n"
    open(dst, "w").write(head + "".join(blocks[h] for h in order))
    print(f"{len(order)} programs exported to {dst}")
    for k, n in why.most_common(): print(f"  {n:5} left out: {k}")


if __name__ == "__main__":
    main()
