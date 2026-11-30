#!/usr/bin/env python3
"""Checks the plans of `amd-direct isa-access` (out/access/<hash>.txt) by concrete execution.

Each program is walked along random control-flow paths, executing its scalar instructions on
concrete values taken from LLVM's text (out/oracle2), independently of the Rust decoder and of
the data-flow pass: registers start random, memory is a fixed hash of the address, every scalar
result this script does not compute exactly becomes a fresh random value, and vector lanes hold
what v_writelane_b32 put there until anything else writes the register. At every site listed in
the plan the concrete registers must agree with what the plan says they hold:

  T<n>+off              base pair + immediate (+ offset register) is that address in table n
  D<n> / D<n>+off       the descriptor registers hold the dwords of descriptor n's slot
  ...+register          the same, ignoring the offset register

A random value never matches by chance, so a pass means the plan's claims held on every path
walked. Usage: tools/access_check.py [every_nth_program] [walks] (run from the repository root).
"""
import glob, os, random, re, struct, sys, zlib

M32, M48, M64 = 0xFFFFFFFF, (1 << 48) - 1, (1 << 64) - 1
CODE_BASE = 0x00007A0000000000


def mem32(addr):
    # Addresses are 48 bits: the code truncates the high half of a pointer before using it.
    return zlib.crc32(struct.pack('<Q', addr & M48), 0x5EED) & M32


def mem64(addr):
    return mem32(addr) | mem32(addr + 4) << 32


def offsets(h):
    """Byte offset of every instruction, from the marker-separated split of the program."""
    raw = bytes(int(x, 16) for x in open(f'out/split/{h}.hex').read().split())
    out, o, cur = [], 0, 0
    for (w,) in struct.iter_unpack('<I', raw):
        if w == 0xBF8003FE:
            out.append(o * 4)
            o += cur
            cur = 0
        else:
            cur += 1
    return out


REG = re.compile(r'^(?:s(\d+)|s\[(\d+):(\d+)\]|ttmp(\d+)|(vcc_lo|vcc_hi|vcc|exec_lo|exec_hi|exec|m0|null))$')
NAMED = {'vcc_lo': (106, 1), 'vcc_hi': (107, 1), 'vcc': (106, 2), 'exec_lo': (126, 1), 'exec_hi': (127, 1), 'exec': (126, 2), 'm0': (124, 1), 'null': (125, 1)}
VREG = re.compile(r'^v(\d+)$|^v\[(\d+):(\d+)\]$')


def sreg(tok):
    """(first register, count) of a scalar register operand, or None."""
    m = REG.match(tok)
    if not m:
        return None
    if m.group(1):
        return int(m.group(1)), 1
    if m.group(2):
        return int(m.group(2)), int(m.group(3)) - int(m.group(2)) + 1
    if m.group(4):
        return 108 + int(m.group(4)), 1
    return NAMED[m.group(5)]


def vreg(tok):
    m = VREG.match(tok)
    if not m:
        return None
    if m.group(1):
        return int(m.group(1)), 1
    return int(m.group(2)), int(m.group(3)) - int(m.group(2)) + 1


def const(tok):
    try:
        return int(tok, 0) & M64
    except ValueError:
        return None


class Machine:
    def __init__(self, rng, wave64):
        self.rng = rng
        self.s = [rng.getrandbits(32) for _ in range(128)]
        self.entry = list(self.s)
        self.scc = 0
        self.lanes = {}
        self.wave64 = wave64
        self.last = {}  # site offset -> address of its last register-offset load

    def rnd(self):
        return self.rng.getrandbits(32)

    def get(self, tok):
        """32-bit value of a scalar source operand."""
        r = sreg(tok)
        if r:
            return 0 if r[0] == 125 else self.s[r[0]]
        c = const(tok)
        return (c & M32) if c is not None else self.rnd()

    def get64(self, tok):
        r = sreg(tok)
        if r:
            if r[0] == 125:
                return 0
            return self.s[r[0]] | self.s[min(r[0] + 1, 127)] << 32
        c = const(tok)
        if c is None:
            return self.rnd() | self.rnd() << 32
        return c

    def put(self, reg, n, value=None):
        for k in range(n):
            if reg + k != 125 and reg + k < 128:
                self.s[reg + k] = self.rnd() if value is None else (value >> (32 * k)) & M32


def shl_add(n):
    return lambda m, a, b: ((a << n) + b) & M32


SOP2 = {
    's_and_b32': lambda m, a, b: a & b,
    's_or_b32': lambda m, a, b: a | b,
    's_xor_b32': lambda m, a, b: a ^ b,
    's_andn2_b32': lambda m, a, b: a & ~b & M32,
    's_orn2_b32': lambda m, a, b: (a | ~b) & M32,
    's_nand_b32': lambda m, a, b: ~(a & b) & M32,
    's_nor_b32': lambda m, a, b: ~(a | b) & M32,
    's_lshl_b32': lambda m, a, b: (a << (b & 31)) & M32,
    's_lshr_b32': lambda m, a, b: a >> (b & 31),
    's_mul_i32': lambda m, a, b: (a * b) & M32,
    's_min_u32': lambda m, a, b: min(a, b),
    's_max_u32': lambda m, a, b: max(a, b),
    's_lshl1_add_u32': shl_add(1),
    's_lshl2_add_u32': shl_add(2),
    's_lshl3_add_u32': shl_add(3),
    's_lshl4_add_u32': shl_add(4),
    's_bfm_b32': lambda m, a, b: (((1 << (a & 31)) - 1) << (b & 31)) & M32,
    's_pack_ll_b32_b16': lambda m, a, b: (a & 0xFFFF) | (b & 0xFFFF) << 16,
    's_cselect_b32': lambda m, a, b: a if m.scc else b,
}
NO_WRITE = ('s_cmp', 's_bitcmp', 's_cbranch', 's_branch', 's_waitcnt', 's_nop', 's_endpgm', 's_barrier', 's_trap', 's_inst_prefetch', 's_setreg')


def step(m, name, ops, off, length):
    """Executes one instruction's effect on scalar registers and lanes."""
    masks = 2 if m.wave64 else 1
    if name.startswith('s_'):
        if name.startswith(NO_WRITE):
            if name.startswith(('s_cmp', 's_bitcmp')):
                m.scc = m.rng.getrandbits(1)
            return
        d = sreg(ops[0])
        if name.startswith(('s_load_dword', 's_buffer_load_dword')):
            n = int(name.split('x')[1]) if 'x' in name.split('dword')[1] else 1
            imm, idx = 0, 0
            rest = ' '.join(ops[2:]).split()
            for t in rest:
                if t.startswith('offset:'):
                    imm = int(t[7:], 0)
                elif sreg(t):
                    idx = m.get(t)
                else:
                    imm = int(t, 0)
            b = sreg(ops[1])[0]
            if name.startswith('s_load'):
                base = m.s[b] | m.s[b + 1] << 32
            else:
                base = m.s[b] | (m.s[b + 1] & 0xFFFF) << 32
            addr = (base + imm + idx) & M64
            m.last[off] = addr
            for k in range(n):
                m.put(d[0] + k, 1, mem32(addr + 4 * k))
            return
        srcs = ops[1:]
        if name in ('s_mov_b32',):
            m.put(d[0], 1, m.get(srcs[0]))
        elif name == 's_mov_b64':
            m.put(d[0], 2, m.get64(srcs[0]))
        elif name == 's_movk_i32':
            m.put(d[0], 1, int(srcs[0], 0) & M32)
        elif name == 's_getpc_b64':
            m.put(d[0], 2, CODE_BASE + off + length)
        elif name in ('s_add_u32', 's_add_i32', 's_addk_i32'):
            a, b = (m.get(ops[0]), m.get(srcs[0])) if name == 's_addk_i32' else (m.get(srcs[0]), m.get(srcs[1]))
            m.put(d[0], 1, (a + b) & M32)
            m.scc = (a + b) >> 32 if name == 's_add_u32' else m.rng.getrandbits(1)
        elif name == 's_addc_u32':
            a, b = m.get(srcs[0]), m.get(srcs[1])
            t = a + b + m.scc
            m.put(d[0], 1, t & M32)
            m.scc = t >> 32
        elif name in ('s_sub_u32', 's_sub_i32'):
            a, b = m.get(srcs[0]), m.get(srcs[1])
            m.put(d[0], 1, (a - b) & M32)
            m.scc = int(b > a) if name == 's_sub_u32' else m.rng.getrandbits(1)
        elif name == 's_bfe_u64':
            a, c = m.get64(srcs[0]), m.get(srcs[1])
            o, w = c & 63, (c >> 16) & 127
            m.put(d[0], 2, (a >> o) & ((1 << w) - 1) if w else 0)
        elif name == 's_bfm_b64':
            m.put(d[0], 2, (((1 << (m.get(srcs[0]) & 63)) - 1) << (m.get(srcs[1]) & 63)) & M64)
        elif name == 's_cselect_b64':
            m.put(d[0], 2, m.get64(srcs[0]) if m.scc else m.get64(srcs[1]))
        elif name == 's_bitset1_b32':
            m.put(d[0], 1, m.s[d[0]] | 1 << (m.get(srcs[0]) & 31))
        elif name == 's_bitset0_b32':
            m.put(d[0], 1, m.s[d[0]] & ~(1 << (m.get(srcs[0]) & 31)) & M32)
        elif name == 's_not_b32':
            m.put(d[0], 1, ~m.get(srcs[0]) & M32)
        elif name == 's_brev_b32':
            m.put(d[0], 1, int(f'{m.get(srcs[0]):032b}'[::-1], 2))
        elif name == 's_mulk_i32':
            m.put(d[0], 1, (m.s[d[0]] * (int(srcs[0], 0) & M32)) & M32)
        elif name in SOP2:
            a, b = m.get(srcs[0]), m.get(srcs[1])
            m.put(d[0], 1, SOP2[name](m, a, b))
            if name != 's_cselect_b32':
                m.scc = m.rng.getrandbits(1)
        else:
            m.put(d[0], d[1])
            if 'saveexec' in name:
                m.put(126, 2 if name.endswith('b64') else 1)
            m.scc = m.rng.getrandbits(1)
        return
    if name.startswith('v_'):
        base = name
        for suf in ('_e32', '_e64', '_sdwa', '_dpp8', '_dpp'):
            if base.endswith(suf):
                base = base[: -len(suf)]
        if base == 'v_writelane_b32':
            v, lane = vreg(ops[0])[0], const(ops[2])
            if lane is None:
                for k in [k for k in m.lanes if k[0] == v]:
                    del m.lanes[k]
            else:
                m.lanes[(v, lane & 63)] = m.get(ops[1])
            return
        if base == 'v_readlane_b32':
            v, lane = vreg(ops[1])[0], const(ops[2])
            d = sreg(ops[0])
            m.put(d[0], 1, m.lanes.get((v, lane & 63)) if lane is not None else None)
            return
        if base.startswith('v_cmpx'):
            m.put(126, masks)
            return
        first = sreg(ops[0])
        if first:
            m.put(first[0], masks if base.startswith('v_cmp') else first[1])
            if base.startswith(('v_cmp', 'v_readfirstlane')):
                return
        if '_co_' in base or base.startswith(('v_mad_u64', 'v_mad_i64')):
            c = sreg(ops[1])
            if c:
                m.put(c[0], masks)
    # Any vector destination invalidates the lanes of that register.
    stores = name.startswith(('buffer_store', 'image_store', 'ds_write', 'flat_store', 'tbuffer_store'))
    if not stores and ops:
        v = vreg(ops[0])
        if v:
            for r in range(v[0], v[0] + v[1]):
                for k in [k for k in m.lanes if k[0] == r]:
                    del m.lanes[k]


class Plan:
    def __init__(self, h):
        self.tables, self.descs, self.sums, self.ands, self.sites = {}, {}, {}, {}, {}
        section = ''
        for line in open(f'out/access/{h}.txt'):
            if line.strip() and not line.startswith(' '):
                section = line.split()[0]
                if section == 'program':
                    self.wave64 = 'wave64' in line
                continue
            t = line.split()
            if section == 'tables' and len(t) > 2 and t[1] == '@':
                self.tables[t[0]] = t[2]
            elif section == 'descriptors:' and len(t) > 3 and t[2] == '@':
                self.descs[t[0]] = (t[1], t[3])
            elif section == '64-bit' and len(t) == 5:
                self.sums[t[0]] = (t[2], t[4])
            elif section == 'masked' and len(t) == 5:
                self.ands[t[0]] = (t[2], int(t[4], 16))
            elif section == 'sites:' and t:
                self.sites.setdefault(int(t[0][1:], 16), []).append(t[2:])


class Unknown(Exception):
    pass


def value32(p, m, atom):
    """Concrete value of the dword a plan location names."""
    if atom.endswith('(hi)'):
        return value64(p, m, atom[:-4]) >> 32
    return value64(p, m, atom, low_only=True) & M32


def value64(p, m, atom, low_only=False):
    """Concrete 64-bit value whose low dword is at the named location."""
    mm = re.match(r'^ud\[(\d+)\]$|^s(\d+)@entry$', atom)
    if mm:
        n = int(mm.group(1) or mm.group(2))
        return m.entry[n] | (0 if low_only else m.entry[n + 1] << 32)
    if atom.startswith('code+'):
        return CODE_BASE + int(atom[5:], 0)
    if atom.startswith('and'):
        a, mask = p.ands[atom]
        return value64(p, m, a, low_only) & (mask | M32 << 32)
    if atom.startswith('sum'):
        a, b = p.sums[atom]
        return (value64(p, m, a) + value64(p, m, b)) & M64
    mm = re.match(r'^(T\d+)\+(0x[0-9a-f]+)$', atom)
    if mm:
        return mem64(table_addr(p, m, mm.group(1)) + int(mm.group(2), 16))
    mm = re.match(r'^(D\d+):(0x[0-9a-f]+)$', atom)
    if mm:
        return mem64(buffer_base(p, m, mm.group(1)) + int(mm.group(2), 16))
    mm = re.match(r'^[TD]\d+:?\[reg@(0x[0-9a-f]+)\]\+(0x[0-9a-f]+)$', atom)
    if mm:
        site = int(mm.group(1), 16)
        if site not in m.last:
            raise Unknown(atom)
        return mem64(m.last[site] + int(mm.group(2), 16))
    raise Unknown(atom)


def table_addr(p, m, t):
    return value64(p, m, p.tables[t])


def desc_words(p, m, d, n):
    """The dwords the plan says descriptor d's registers hold (None where not claimed)."""
    cls, at = p.descs[d]
    if at.startswith('built:'):
        if at == 'built:?':
            raise Unknown(at)
        atom, add = at[6:].rsplit('+', 1)
        v = (value64(p, m, atom) + int(add, 16)) & M64
        return [v & M32, ('hi16', (v >> 32) & 0xFFFF)] + [None] * (n - 2)
    mm = re.match(r'^(.*?)(\d+)\]$', at) if at.startswith('ud[') else None
    out = []
    for k in range(n):
        if mm:
            out.append(m.entry[int(mm.group(2)) + k])
        elif at.endswith('@entry'):
            out.append(m.entry[int(at[1:-6]) + k])
        else:
            head, off = at.rsplit('+', 1) if '+' in at else at.rsplit(':', 1)
            sep = '+' if '+' in at else ':'
            out.append(value32(p, m, f'{head}{sep}{int(off, 16) + 4 * k:#x}'))
    return out


def buffer_base(p, m, d):
    w = desc_words(p, m, d, 2)
    hi = w[1][1] if isinstance(w[1], tuple) else w[1] & 0xFFFF
    return w[0] | hi << 32


def check_site(p, m, name, ops, claims):
    """Returns a list of mismatch descriptions for one instruction."""
    bad = []
    for claim in claims:
        what = claim[0]
        try:
            if what == 'unresolved':
                continue
            if name.startswith('s_load'):
                t, off = re.match(r'^(T\d+)\+(0x[0-9a-f]+)', what).groups()
                imm = 0
                for tok in ' '.join(ops[2:]).split():
                    if tok.startswith('offset:'):
                        imm = int(tok[7:], 0)
                    elif not sreg(tok):
                        imm = int(tok, 0)
                    elif not what.endswith('+register'):
                        imm += m.get(tok)
                b = sreg(ops[1])[0]
                got = ((m.s[b] | m.s[b + 1] << 32) + imm) & M48
                want = (table_addr(p, m, t) + int(off, 16)) & M48
                if want != got:
                    bad.append(f'{name} {" ".join(ops)}: plan {what} = {want:#x}, registers give {got:#x}')
                continue
            sampler = what == 'sampler'
            d = claim[1] if sampler else re.match(r'^(D\d+)', what).group(1)
            if name.startswith('s_buffer_load'):
                reg, n = sreg(ops[1])[0], 4
            else:
                regs = [sreg(o.split()[0]) for o in ops if sreg(o.split()[0])]
                regs = [r for r in regs if r[1] >= 4]
                reg, n = (regs[-1] if sampler or len(regs) == 1 else regs[0])
                n = min(n, 8)
            for k, w in enumerate(desc_words(p, m, d, n)):
                got = m.s[reg + k]
                ok = w is None or (got & 0xFFFF == w[1] if isinstance(w, tuple) else got == w)
                if not ok and k == 1 and (got & 0xFFFF) == (w & 0xFFFF if not isinstance(w, tuple) else w[1]):
                    ok = True  # stride or flag bits or-ed into the high half of a pointer
                if not ok:
                    bad.append(f'{name} {" ".join(ops)}: plan {" ".join(claim)} word {k} = {w}, register s{reg + k} = {got:#x}')
                    break
        except Unknown:
            continue
    return bad


def run(h, walks, rng):
    text = open(f'out/oracle2/{h}.txt').read().split('\n')
    offs = offsets(h)
    n = min(len(text), len(offs))
    at = {o: i for i, o in enumerate(offs[:n])}
    p = Plan(h)
    parsed = []
    for i in range(n):
        name, _, rest = text[i].partition(' ')
        ops = [o.strip() for o in re.split(r',\s*(?![^\[]*\])', rest)] if rest else []
        length = (offs[i + 1] - offs[i]) if i + 1 < n else 4
        parsed.append((name, ops, length))
    checked, bad, seen = 0, [], set()
    visits = [0] * (n + 1)
    for _ in range(walks):
        m = Machine(rng, p.wave64)
        i, steps = 0, 0
        while i < n and steps < 3 * n + 2000:
            steps += 1
            visits[i] += 1
            name, ops, length = parsed[i]
            off = offs[i]
            if off in p.sites:
                seen.add(off)
                checked += 1
                for b in check_site(p, m, name, ops, p.sites[off]):
                    bad.append(f'{h}@{off:#x} {b}')
            if name == 's_endpgm':
                break
            if name.startswith(('s_branch', 's_cbranch')):
                t = off + 4 + 4 * ((int(ops[0], 0) ^ 0x8000) - 0x8000)
                # Conditions are not evaluated: take the less visited side, so that repeated
                # walks spread over the program.
                taken, fall = visits[at[t]], visits[i + 1]
                if name == 's_branch' or taken < fall or (taken == fall and rng.getrandbits(1)):
                    i = at[t]
                    continue
            else:
                step(m, name, ops, off, length // 4 * 4)
            i += 1
    return checked, bad, len(seen), len(p.sites)


def main():
    nth = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    walks = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    rng = random.Random(12345)
    progs = sorted(os.path.basename(f)[:-4] for f in glob.glob('out/access/*.txt'))[::nth]
    total, bad, seen, sites = 0, [], 0, 0
    for h in progs:
        c, b, s, n = run(h, walks, rng)
        total += c
        bad += b
        seen += s
        sites += n
    print(f'{len(progs)} programs, {walks} walks each: {total} site checks, {seen} of {sites} distinct sites reached, {len(bad)} mismatches')
    for b in bad[:40]:
        print('  ' + b)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
