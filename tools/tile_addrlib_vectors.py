#!/usr/bin/env python3
"""Writes src/tile/addrlib_vectors.rs: for a set of textures, where Mesa's addrlib itself puts
their elements, for the unit tests to hold src/tile.rs against.

    python3 tools/tile_addrlib_vectors.py [ref/mesa/addrlib] > src/tile/addrlib_vectors.rs

Builds tools/tile_addrlib_vectors.cpp together with addrlib's own source files (Mesa
src/amd/addrlib: inc/addrinterface.h, inc/addrtypes.h, src/amdgpu_asic_addr.h, src/core/*,
src/gfx10/*, src/chip/gfx10/gfx10_gb_reg.h, kept in one flat directory) and runs it. Objects go to
a temporary directory.

The textures are chosen for the places a layout goes wrong: sizes at, one under and one over a
block and half a block (the mip tail limit), single rows and columns, sizes that are not powers
of two, one level, two levels, a full chain and more levels than the size has texels for, array
layers, cubes, volumes around a block depth, block-compressed textures down to one texel, and
pipe-bank XOR values.

With --cases the texture descriptions are printed instead, one per line as the tool reads them
(mode format width height depth levels layers volume pipe_bank_xor), for feeding the built tool
set up as another part, or the emulator's tool (tools/tile_kyty_vectors.cpp, which takes the
same line without the last field).
"""
import os
import subprocess
import sys
import tempfile

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ADDRLIB = ARGS[0] if ARGS else "ref/mesa/addrlib"
HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = ["addrlib.cpp", "addrlib2.cpp", "addrobject.cpp", "addrelemlib.cpp", "coord.cpp", "gfx10addrlib.cpp",
           "addrswizzler.cpp"]

LINEAR, S_256B, S_4KB, S_64KB, S_T, Z_X, R_X = 0, 1, 5, 9, 0x11, 0x18, 0x1B
MODES = [LINEAR, S_256B, S_4KB, S_64KB, S_T, Z_X, R_X]
# One format number per element size: 8_UNORM, 16_UNORM, 8_8_8_8_UNORM, 16_16_16_16_FLOAT,
# 32_32_32_32_FLOAT; BC1 and BC3 for 8- and 16-byte blocks of 4x4 texels.
PLAIN = {1: 1, 7: 2, 56: 4, 71: 8, 77: 16}
COMPRESSED = {169: 8, 173: 16}


def block(mode, size, volume):
    """Block width, height and depth in elements; only used to pick sizes around them."""
    log2 = size.bit_length() - 1
    if mode == LINEAR:
        return 256 // size, 1, 1
    if volume and mode in (S_4KB, S_64KB, S_T):
        thick_4k = [[4, 4, 4], [3, 4, 4], [3, 4, 3], [3, 3, 3], [2, 3, 3]]
        thick_64k = [[6, 5, 5], [5, 5, 5], [5, 5, 4], [5, 4, 4], [4, 4, 4]]
        w, h, d = (thick_4k if mode == S_4KB else thick_64k)[log2]
        return 1 << w, 1 << h, 1 << d
    bits = {S_256B: 8, S_4KB: 12}.get(mode, 16) - log2
    w = (bits + 1) // 2
    return 1 << w, 1 << (bits - w), 1


def full(*size):
    """Levels of a full mip chain."""
    return max(size).bit_length()


def cases():
    seen = set()

    def emit(*case):
        if case not in seen:
            seen.add(case)
            yield case

    for mode in MODES:
        for fmt, size in PLAIN.items():
            bw, bh, _ = block(mode, size, False)
            sizes = [(bw // 2, bh), (bw // 2 + 1, bh), (bw // 2, bh + 1), (bw, bh), (bw + 1, bh + 1), (bw - 1, bh - 1),
                     (2 * bw, 2 * bh), (2 * bw + 1, bh // 2 + 1), (1, 700), (700, 1), (3, 3), (2, 1), (bw // 2, 1),
                     (1, bh), (5 * bw // 2 - 1, 3 * bh + 1)]
            for w, h in sizes:
                w, h = max(w, 1), max(h, 1)
                for layers in (1, 2):
                    yield from emit(mode, fmt, w, h, 1, full(w, h), layers, 0, 0)
                yield from emit(mode, fmt, w, h, 1, 1, 1, 0, 0)
                yield from emit(mode, fmt, w, h, 1, min(2, full(w, h)), 1, 0, 0)
            yield from emit(mode, fmt, 48, 40, 1, 6, 6, 0, 0)    # a cube
            yield from emit(mode, fmt, 20, 12, 1, 3, 35, 0, 0)   # more layers than slice XOR values
            yield from emit(mode, fmt, 4, 4, 1, 16, 1, 0, 0)     # the most levels a descriptor can name
            if mode != S_256B:
                vw, vh, vd = block(mode, size, True)
                for w, h, d in [(vw, vh, vd), (vw + 1, vh + 1, vd + 1), (vw - 1, vh - 1, vd - 1), (vw // 2, vh, vd),
                                (vw, vh // 2, vd // 2), (2 * vw + 3, vh + 1, 3 * vd + 1), (3, 3, 3), (1, 1, 9),
                                (5, 1, 1), (64, 64, 64), (17, 33, 2)]:
                    w, h, d = max(w, 1), max(h, 1), max(d, 1)
                    yield from emit(mode, fmt, w, h, d, full(w, h, d), 1, 1, 0)
                    yield from emit(mode, fmt, w, h, d, 1, 1, 1, 0)
                    # As many levels as width and height give: fewer than the depth would.
                    yield from emit(mode, fmt, w, h, d, full(w, h), 1, 1, 0)
            if mode in (Z_X, R_X):
                for xor in (0x01, 0x45, 0x8A, 0xFF, 0x3FF):
                    yield from emit(mode, fmt, 300, 200, 1, 5, 3, 0, xor)
                yield from emit(mode, fmt, 70, 70, 20, 3, 1, 1, 0xCF)
        for fmt, size in COMPRESSED.items():
            bw, bh, _ = block(mode, size, False)
            for w, h in [(1, 1), (4, 4), (5, 5), (8, 8), (17, 9), (2 * bw, 4 * bh), (2 * bw + 1, 4 * bh),
                         (4 * bw, 4 * bh), (4 * bw + 1, 4 * bh + 3), (4 * bw - 1, 2 * bh - 1), (333, 77)]:
                yield from emit(mode, fmt, w, h, 1, full(w, h), 1, 0, 0)
                yield from emit(mode, fmt, w, h, 1, 1, 2, 0, 0)
            if mode != S_256B:
                yield from emit(mode, fmt, 36, 20, 9, 6, 1, 1, 0)


def run():
    with tempfile.TemporaryDirectory() as tmp:
        exe = os.path.join(tmp, "vectors")
        subprocess.run(
            ["g++", "-std=c++17", "-O2", "-w", "-DLITTLEENDIAN_CPU", "-I" + ADDRLIB,
             os.path.join(HERE, "tile_addrlib_vectors.cpp")] + [os.path.join(ADDRLIB, s) for s in SOURCES]
            + ["-o", exe],
            check=True)
        text = "".join("%d %d %d %d %d %d %d %d %d\n" % c for c in cases())
        return subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.splitlines()


def main():
    if "--cases" in sys.argv:
        for c in cases():
            print("%d %d %d %d %d %d %d %d %d" % c)
        return
    out = run()

    print("//! Generated by tools/tile_addrlib_vectors.py from Mesa's addrlib (src/amd/addrlib, built from")
    print("//! its own source and set up as a GFX10 part with 16 pipes, no RB+ and the depth mip-tail fix).")
    print("//! Do not edit by hand.")
    print("//!")
    print("//! One entry per texture: mode, format, [width, height, depth], levels, layers, volume, pipe-bank")
    print("//! XOR, then the surface's total size, the size of one slice holding a mip chain, the first")
    print("//! tail level, the number of elements, and the FNV-1a hash of every element's byte offset as a")
    print("//! little-endian u64, levels in order, each slice by slice and row by row. `None` where")
    print("//! addrlib refuses the description.")
    print()
    print("pub struct V(")
    print("    pub u32,")
    print("    pub u32,")
    print("    pub [u32; 3],")
    print("    pub u32,")
    print("    pub u32,")
    print("    pub bool,")
    print("    pub u32,")
    print("    pub Option<(u64, u64, u32, u64, u64)>,")
    print(");")
    print()
    print("#[rustfmt::skip]")
    print("pub const VECTORS: &[V] = &[")
    for line in out:
        f = line.split()
        mode, fmt, w, h, d, levels, layers, volume, xor = (int(v) for v in f[:9])
        if f[9] == "unsupported":
            layout = "None"
        else:
            total, slice_size, first_tail, elements, digest = (int(v) for v in f[9:])
            layout = "Some((%#x, %#x, %d, %d, %#018x))" % (total, slice_size, first_tail, elements, digest)
        print("    V(%#x, %d, [%d, %d, %d], %d, %d, %s, %#x, %s),"
              % (mode, fmt, w, h, d, levels, layers, "true" if volume else "false", xor, layout))
    print("];")


main()
