#!/usr/bin/env python3
"""Checks by concrete execution that a sampling site without a sampler descriptor in its access
plan really builds its S# from immediates in the code.

Uses the machine of tools/access_check.py: the scalar code is executed from LLVM's text
(out/oracle2) along random control-flow paths, registers start random, memory is a hash of the
address, and every result the machine does not compute is a fresh random value. At every
image_sample*/image_gather* site for which out/access/<hash>.txt has no `sampler D<n>` claim, the
four sampler registers are recorded. A sampler made of immediates shows the same four words on
every walk; a word that comes from a register at entry, from memory or from a vector lane is
different on every walk and never repeats.

Usage: sampler_check.py <plan file with P lines> [walks]   (run from the repository root)
Prints the distinct S# values with their site counts; exits 1 if a site varies or is not reached."""
import collections, random, re, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import access_check as ac


def run(h, walks, rng):
    """(sites without a sampler descriptor, per site the S# words seen and on how many walks)."""
    text = open(f'out/oracle2/{h}.txt').read().split('\n')
    offs = ac.offsets(h)
    n = min(len(text), len(offs))
    at = {o: i for i, o in enumerate(offs[:n])}
    p = ac.Plan(h)
    parsed = []
    for i in range(n):
        name, _, rest = text[i].partition(' ')
        ops = [o.strip() for o in re.split(r',\s*(?![^\[]*\])', rest)] if rest else []
        length = (offs[i + 1] - offs[i]) if i + 1 < n else 4
        parsed.append((name, ops, length))
    sites = set()
    for i in range(n):
        name = parsed[i][0]
        if name.startswith('image_') and ('sample' in name or 'gather' in name):
            if not any(c and c[0] == 'sampler' for c in p.sites.get(offs[i], [])):
                sites.add(offs[i])
    seen = collections.defaultdict(collections.Counter)
    visits = [0] * (n + 1)
    for _ in range(walks):
        m = ac.Machine(rng, p.wave64)
        i, steps, hit = 0, 0, set()
        while i < n and steps < 3 * n + 2000:
            steps += 1
            visits[i] += 1
            name, ops, length = parsed[i]
            off = offs[i]
            if off in sites and off not in hit:
                hit.add(off)
                # Operands: data, coordinates, the T# (8 registers), the S# (4 registers).
                regs = [r for r in (ac.sreg(o.split()[0]) for o in ops) if r and r[1] >= 4]
                if len(regs) != 2 or regs[1][1] != 4:
                    sys.exit(f'{h}@{off:#x}: unexpected operands {ops}')
                seen[off][tuple(m.s[regs[1][0]:regs[1][0] + 4])] += 1
            if name == 's_endpgm':
                break
            if name.startswith(('s_branch', 's_cbranch')):
                t = off + 4 + 4 * ((int(ops[0], 0) ^ 0x8000) - 0x8000)
                taken, fall = visits[at[t]], visits[i + 1]
                if name == 's_branch' or taken < fall or (taken == fall and rng.getrandbits(1)):
                    i = at[t]
                    continue
            else:
                ac.step(m, name, ops, off, length // 4 * 4)
            i += 1
    return sites, seen


def main():
    hashes = [l.split()[1] for l in open(sys.argv[1]) if l.startswith('P ')]
    walks = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    rng = random.Random(777)
    total = constant = 0
    values, bad = collections.Counter(), []
    for h in hashes:
        sites, seen = run(h, walks, rng)
        total += len(sites)
        for s in sorted(sites):
            c = seen.get(s, {})
            if len(c) == 1 and sum(c.values()) >= 2:
                constant += 1
                values[next(iter(c))] += 1
            else:
                bad.append(f'{h}@{s:#x}: ' + ('not reached twice' if len(c) < 2 else f'{len(c)} different values'))
    print(f'{len(hashes)} programs, {walks} walks each: {total} sampling sites without a sampler descriptor, '
          f'{constant} hold the same four words on every walk, {len(bad)} do not')
    for v, n in values.most_common():
        print(f'  {n:5}  ' + ' '.join(f'{x:#x}' for x in v))
    for b in bad[:40]:
        print('  ' + b)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
