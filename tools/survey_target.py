#!/usr/bin/env python3
"""For every LLVM mnemonic in the PS5 corpus (out/oracle2), tries to assemble up to N sample
instructions for a target cpu. A mnemonic that assembles needs only re-encoding; one that does
not needs lowering. Usage: survey_target.py gfx1200 out/rdna4/survey.txt"""
import glob, re, subprocess, collections, sys
cpu, outp = sys.argv[1], sys.argv[2]
N = 40
samples = collections.defaultdict(list); counts = collections.Counter()
for f in glob.glob("out/oracle2/*.txt"):
    for l in open(f):
        l = l.rstrip("\n")
        if l.startswith("<"): continue
        mn = l.split(" ")[0]; counts[mn] += 1
        if len(samples[mn]) < N and l not in samples[mn]: samples[mn].append(l)
lines, owner = [], []
for mn, ss in sorted(samples.items()):
    for s in ss: lines.append(s); owner.append(mn)
r = subprocess.run(["/usr/bin/llvm-mc-21", "-arch=amdgcn", f"-mcpu={cpu}", "--show-encoding"], input="\n".join(lines) + "\n", capture_output=True, text=True)
errs = collections.defaultdict(list)
for m in re.finditer(r"<stdin>:(\d+):\d+: error: (.*)", r.stderr):
    errs[int(m.group(1)) - 1].append(m.group(2))
res = collections.defaultdict(lambda: [0, 0, collections.Counter(), None])
for i, (l, mn) in enumerate(zip(lines, owner)):
    if i in errs:
        res[mn][1] += 1; res[mn][2][errs[i][0]] += 1
        res[mn][3] = res[mn][3] or l
    else: res[mn][0] += 1
tot = sum(counts.values())
full = [m for m in res if res[m][1] == 0]; none = [m for m in res if res[m][0] == 0]; part = [m for m in res if res[m][0] and res[m][1]]
with open(outp, "w") as out:
    out.write(f"# {cpu}: {len(res)} mnemonics, {tot} instructions\n")
    out.write(f"# assemble as written: {len(full)} mnemonics, {sum(counts[m] for m in full)} instructions\n")
    out.write(f"# never assemble:      {len(none)} mnemonics, {sum(counts[m] for m in none)} instructions\n")
    out.write(f"# sometimes:           {len(part)} mnemonics, {sum(counts[m] for m in part)} instructions\n")
    for m in sorted(none + part, key=lambda m: -counts[m]):
        ok, bad, e, ex = res[m]
        out.write(f"{counts[m]:8} {m:30} ok {ok:2} bad {bad:2}  {e.most_common(1)[0][0][:60]:60}  {ex}\n")
print(open(outp).read().split("\n1")[0] if False else "".join(open(outp).readlines()[:4]))
