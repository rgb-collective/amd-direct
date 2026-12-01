#!/usr/bin/env python3
"""Census of the compute programs that write images, from the access plans of
`amd-direct isa-access` (out/access/<hash>.txt) joined with LLVM's text (out/oracle2/<hash>.txt)
by instruction offset (out/split/<hash>.hex).

For every program with an image_store* or image_atomic* instruction it reports where each T# and
S# lives, the dim: and dmask: of every image site, the thread-group shape, and what the program
needs beyond a static plan. The programs are sorted into nested sets, from "every descriptor at a
constant place" outwards; the first sets are the ones tools/access_export_images.py exports.

Usage: image_census.py [out/access] [output directory]
Writes <output directory>/image_writers.tsv and prints the summary."""
import collections, glob, os, re, struct, sys

HEAD = re.compile(r"^program (\w+) wave(\d+) code_dw (\d+) instructions (\d+)")
DISP = re.compile(r"^dispatch threads \[(\d+), (\d+), (\d+)\] groups \[(\d+), (\d+), (\d+)\] user_sgprs (\d+)")
TLINE = re.compile(r"^  T(\d+) @ (\S+) = (.*?)   depth (\d+)(?:   window \[(0x[0-9a-f]+), (0x[0-9a-f]+)\))?(.*)$")
DLINE = re.compile(r"^  D(\d+) (T#|S#|V#) @ (\S+) = (.*?)   table depth (\d+)   (read\+write|read|write)(   NOT STATIC)?\s*$")
SITE = re.compile(r"^  @(0x[0-9a-f]+) (\S+) (.*)$")
IMG = re.compile(r"^\s*(image_\w+)\s.*?dmask:(0x[0-9a-f]+) dim:SQ_RSRC_IMG_(\w+)(.*)$")
IMPLICIT_LOD = ("image_sample", "image_sample_c", "image_sample_b", "image_sample_c_b", "image_sample_cl", "image_sample_c_cl",
                "image_sample_o", "image_sample_c_o", "image_gather4", "image_gather4_c", "image_gather4_o", "image_gather4_c_o")
DIMS = {"1D": "1D", "2D": "2D", "3D": "3D", "CUBE": "cube", "1D_ARRAY": "1Da", "2D_ARRAY": "2Da",
        "2D_MSAA": "2Dms", "2D_MSAA_ARRAY": "2Dmsa"}


def corpus(path):
    """The directory that holds oracle2/ and split/ for an access plan: the plan directory's parent
    (out/access -> out), or out/ under the working directory when the plans are kept elsewhere."""
    base = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    return base if os.path.isdir(os.path.join(base, "oracle2")) else "out"


def offsets(h, base="out"):
    """Byte offset of every instruction, from the marker-separated split of the program."""
    raw = bytes(int(x, 16) for x in open(f"{base}/split/{h}.hex").read().split())
    out, o, cur = [], 0, 0
    for (w,) in struct.iter_unpack("<I", raw):
        if w == 0xBF8003FE:
            out.append(o * 4)
            o += cur
            cur = 0
        else:
            cur += 1
    return out


def where(loc):
    """Class of a descriptor location as the access plan names it."""
    if re.fullmatch(r"T\d+\+0x[0-9a-f]+", loc): return "table"        # constant offset in a table
    if re.fullmatch(r"ud\[\d+\]", loc): return "ud"                   # inline in the user data
    if re.fullmatch(r"D\d+:0x[0-9a-f]+", loc): return "buf"           # constant offset in a buffer
    if re.match(r"D\d+:\[reg@", loc): return "heap"                   # register offset in a buffer
    if loc.startswith("built:code"): return "code"                    # the code's own constants
    if loc.startswith("built:"): return "built"                       # assembled in registers
    return "other"


class Program:
    def __init__(self, path):
        self.hash = os.path.basename(path)[:-4]
        self.tables, self.descs, self.sites = {}, {}, collections.defaultdict(list)
        self.beyond, self.nonstatic, self.vector_mem = [], [], []
        section, last = "", None
        for l in open(path).read().split("\n"):
            if l and not l.startswith(" "):
                m = HEAD.match(l)
                if m: self.wave, self.insts = int(m.group(2)), int(m.group(4)); continue
                m = DISP.match(l)
                if m:
                    g = [int(x) for x in m.groups()]
                    self.threads, self.groups, self.user_sgprs = g[0:3], g[3:6], g[6]
                    continue
                section = l.split(":")[0]
                continue
            if not l.strip(): continue
            if section.startswith("tables"):
                m = TLINE.match(l)
                if m:
                    self.tables[int(m.group(1))] = dict(loc=m.group(2), chain=m.group(3), depth=int(m.group(4)),
                                                        window=(m.group(5), m.group(6)), extra=m.group(7).strip())
            elif section.startswith("descriptors"):
                m = DLINE.match(l)
                if m:
                    last = dict(kind=m.group(2), loc=m.group(3), chain=m.group(4), depth=int(m.group(5)),
                                acc=m.group(6), static=not m.group(7), uses=[], dims=set(), dmasks=set(), ops=collections.Counter())
                    self.descs[int(m.group(1))] = last
                elif l.startswith("  D"):
                    last = None
                elif last is not None:
                    last["uses"].append(l.strip())
            elif section.startswith("global"):
                self.vector_mem.append(l.strip())
            elif section.startswith("not static"):
                self.nonstatic.append(l.strip())
            elif section.startswith("beyond"):
                self.beyond.append(l.strip())
            elif section.startswith("sites"):
                m = SITE.match(l)
                if m: self.sites[int(m.group(1), 16)].append((m.group(2), m.group(3)))
        # Join with the disassembly: one text line per instruction.
        base = corpus(path)
        text = open(f"{base}/oracle2/{self.hash}.txt").read().split("\n")
        off = offsets(self.hash, base)
        self.text = text
        self.image = []      # (offset, mnemonic, dim, dmask, T# descriptor or None, sampler)
        for i, l in enumerate(text[:len(off)]):
            m = IMG.match(l)
            if not m or "bvh" in m.group(1): continue
            name, dmask, dim = m.group(1), int(m.group(2), 16), DIMS[m.group(3)]
            res, samp = None, None
            needs_sampler = "sample" in name or "gather" in name
            reached = off[i] in self.sites
            for mn, what in self.sites.get(off[i], []):
                if what.startswith("sampler D"): samp = int(what[9:])
                elif what.startswith("D"): res = int(what[1:])
            if needs_sampler and samp is None:
                # No sampler descriptor at a reached site: the four words are immediates in the
                # code, unless the plan lists the site as unresolved.
                unresolved = any(x.startswith(f"@{off[i]:#07x} ") and "sampler" in x for x in self.nonstatic)
                samp = "unresolved" if unresolved else ("const" if reached else "unreached")
            self.image.append((off[i], name, dim, dmask, res, samp, reached))
            if res is not None:
                d = self.descs[res]
                d["dims"].add(dim); d["dmasks"].add(dmask); d["ops"][name] += 1
        self.stores = [x for x in self.image if "store" in x[1] or "atomic" in x[1]]
        # Sampling sites that leave the level of detail to the hardware. In a compute program it
        # comes from the differences between neighbouring lanes of the wave, not from an operand.
        self.implicit_lod = sum(1 for x in self.image if x[1] in IMPLICIT_LOD)


def classify(p):
    """The relaxations a program needs, in the order the sets are nested."""
    need = []
    t = [d for d in p.descs.values() if d["kind"] == "T#"]
    s = [d for d in p.descs.values() if d["kind"] == "S#"]
    v = [d for d in p.descs.values() if d["kind"] == "V#"]
    unresolved_img = any("image_* resource" in x for x in p.nonstatic)
    unresolved_smp = any("image_* sampler" in x for x in p.nonstatic)
    unreached_store = any(not x[6] for x in p.stores)
    table_forms = all(re.fullmatch(r"ud\[\d+\]|T\d+\+0x[0-9a-f]+", x["loc"]) and x["window"][0] for x in p.tables.values())
    beyond = " | ".join(p.beyond)
    if not all(x[2] == "2D" for x in p.stores): need.append("store-not-2D")
    if not (p.threads[0] > 1 and p.threads[1] > 1 and p.threads[2] == 1): need.append("threads-not-2D-grid")
    if any(where(d["loc"]) == "built" for d in v): need.append("V#-built")
    if any(where(d["loc"]) == "heap" for d in t + s + v) or "descriptors located by a register offset" in beyond:
        need.append("heap-per-thread" if "descriptors located by a register offset from per-thread" in beyond else "heap-scalar")
    if "s_load at a register offset" in beyond:
        need.append("s_load-reg-per-thread" if "s_load at a register offset from per-thread" in beyond else "s_load-reg-scalar")
    if p.vector_mem: need.append("vector-addressed")
    if unresolved_img or unresolved_smp or "unresolved" in beyond or not table_forms or \
            any(where(d["loc"]) == "other" for d in p.descs.values()):
        need.append("unresolved")
    if unreached_store: need.append("store-unreached")
    return need


ORDER = ["store-not-2D", "threads-not-2D-grid", "V#-built", "heap-scalar", "s_load-reg-scalar",
         "heap-per-thread", "s_load-reg-per-thread", "vector-addressed", "unresolved", "store-unreached"]


def describe(p):
    cols = []
    def dlist(kind, pred):
        out = []
        for n, d in sorted(p.descs.items()):
            if d["kind"] != kind or not pred(d): continue
            ops = ",".join(f"{k.replace('image_', '')}x{c}" for k, c in sorted(d["ops"].items()))
            dm = "/".join(f"{x:#x}" for x in sorted(d["dmasks"]))
            out.append(f"D{n}@{d['loc']}[{where(d['loc'])}]{{{'/'.join(sorted(d['dims']))} {dm} {ops}}}")
        return " ".join(out)
    cols.append(dlist("T#", lambda d: "write" in d["acc"]))
    cols.append(dlist("T#", lambda d: d["acc"] == "read"))
    smp = collections.Counter()
    for x in p.image:
        if x[5] is None: continue
        smp[where(p.descs[x[5]]["loc"]) if isinstance(x[5], int) else x[5]] += 1
    cols.append(" ".join(f"{k}x{c}" for k, c in sorted(smp.items())))
    cols.append(" ".join(f"D{n}@{d['loc']}" for n, d in sorted(p.descs.items()) if d["kind"] == "S#"))
    vw = collections.Counter(f"{where(d['loc'])}:{'w' if 'write' in d['acc'] else 'r'}" for d in p.descs.values() if d["kind"] == "V#")
    cols.append(" ".join(f"{k}x{c}" for k, c in sorted(vw.items())))
    return cols


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "out/access"
    dst = sys.argv[2] if len(sys.argv) > 2 else "out/images"
    os.makedirs(dst, exist_ok=True)
    progs = [Program(f) for f in sorted(glob.glob(os.path.join(src, "*.txt")))]
    writers = [p for p in progs if p.stores]
    rows, sets = [], collections.Counter()
    combos = collections.Counter()
    for p in writers:
        need = classify(p)
        p.need = need
        combos[" + ".join(need) or "nothing"] += 1
        level = max([ORDER.index(x) + 1 for x in need], default=0)
        sets[level] += 1
        store = " ".join(sorted({f"{x[1].replace('image_', '')}:{x[2]}:{x[3]:#x}" for x in p.stores}))
        rows.append([p.hash, str(level), " + ".join(need) or "-", f"wave{p.wave}", str(p.insts),
                     "x".join(map(str, p.threads)), "x".join(map(str, p.groups)), store] + describe(p) +
                    [" | ".join(p.beyond) or "-"])
    rows.sort(key=lambda r: (int(r[1]), r[0]))
    head = ["hash", "level", "needs", "wave", "insts", "threads", "groups_sample", "store_sites", "written_T#", "read_T#",
            "sampler_sites", "S#", "V#", "beyond_static"]
    with open(os.path.join(dst, "image_writers.tsv"), "w") as f:
        f.write("\t".join(head) + "\n")
        for r in rows: f.write("\t".join(r) + "\n")
    print(f"{len(progs)} programs, {len(writers)} write an image (image_store*/image_atomic*)")
    print("nested sets (a program is counted at the outermost relaxation it needs):")
    total = 0
    names = ["writes only 2D images, 2D thread grid, every table and T#/S#/V# at a constant place, no vector-addressed memory"] + \
            [f"+ {x}" for x in ORDER]
    for lvl in range(len(ORDER) + 1):
        total += sets[lvl]
        print(f"  {sets[lvl]:4} (cumulative {total:4})  {names[lvl]}")
    print("exact combinations:")
    for k, n in combos.most_common(): print(f"  {n:4}  {k}")


if __name__ == "__main__":
    main()
