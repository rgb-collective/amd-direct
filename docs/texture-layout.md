# PS5 texture memory layouts (`src/tile.rs`)

`amd_direct::tile` knows where every texel of a PS5 texture is in guest memory, for the seven
tile modes the PS5 uses (the T#'s 5-bit mode field is the GFX10 addrlib swizzle mode number):

| mode | addrlib    | same layout on                     |
|------|------------|------------------------------------|
| 0    | LINEAR     | every GFX10 part                   |
| 1    | 256B_S     | every GFX10 part                   |
| 5    | 4KB_S      | every GFX10 part                   |
| 9    | 64KB_S     | every GFX10 part                   |
| 0x11 | 64KB_S_T   | parts with 16 pipes, RB+ or not    |
| 0x18 | 64KB_Z_X   | parts with 16 pipes and no RB+     |
| 0x1b | 64KB_R_X   | parts with 16 pipes and no RB+     |

The PS5 is a 16-pipe part without RB+. The Raphael iGPU has RB+, so X-mode memory (render
targets, depth) must be copied into a layout it shares with the PS5 before a native replay can
read it, and copied back to compare what it wrote.

## Use

```rust
use amd_direct::tile::{self, Surface, View};

let format = tile::format(71).unwrap();                 // 16_16_16_16_FLOAT, from T# word 1
let rt = Surface::new_2d(tile::R_X_64KB, format, 1920, 1080, 1, 1);

// PS5 memory -> plain rows of elements, one `Level` per mip level
let levels = tile::detile(&rt, &guest_bytes)?;

// -> a picture
let rgb = tile::to_rgb8(format, &levels[0], 0, &View { compress: true, ..View::default() })?;
std::fs::write("rt.ppm", tile::ppm(levels[0].width, levels[0].height, &rgb))?;

// -> memory the iGPU addresses the same way the PS5 would address a 64KB_S texture
let (shadow, shadow_bytes) = tile::retile(&rt, &guest_bytes, tile::S_64KB)?;
// ... patch a copy of the T#: base address, SW_MODE = shadow.mode ...
// and after the dispatch, back to texels for comparison:
let written = tile::detile(&shadow, &shadow_bytes_after)?;
```

`Surface::new_3d` describes a volume. `Layout::new(&surface)` gives sizes, per-level offsets and
`offset(level, x, y, z)` for single elements; `tile_into` writes texels into existing memory
without touching padding. Memory handed to `detile` may stop after the last element
(`Layout::used_size`); it does not have to cover the padding of the last block.

An element is one texel, or one 4x4 block of a BC format. `format(number)` gives a format's
element size, kind and component bit fields; `to_rgb8` handles the unorm, sRGB and float colour
formats (not BC, not integer formats).

Format names are Mesa's, which list a packed format's fields from the most significant bit
down; the components X, Y, Z, W are the fields from the least significant bit up. So 10_11_11
(number 36, the usual R11G11B10 float) has an 11-bit X in bits 0 to 10, and 11_11_10 (43) a
10-bit X in bits 0 to 9; 2_10_10_10 (50) has a 10-bit X in bits 0 to 9 and 10_10_10_2 (44) a
2-bit X in bits 0 and 1. The emulator's source names the same numbers the other way round (its
`k11_11_10Float` is 36).

## Facts the code rests on

- In an X mode the pipe bits of an element's address (bits 8 to 11) are
  `x3^y3^z3, x4^y4^z2, x6^y5^z1, x5^y6^z0` at every element size, z being the array layer or
  depth plane. A block of 8-byte elements is 128x64 and one of 16-byte elements 64x64, so for
  those sizes y6 (and x6) belong to the block's position: the same spot in two neighbouring
  blocks is at different offsets. A 16_16_16_16 float render target is such a surface. The
  equations therefore take level coordinates, not coordinates reduced to the block.
- Mip levels are stored smallest first inside each slice, level 0 last. In the 4 KiB and 64 KiB
  modes the levels from the first one that is at most half a block share one block (the mip
  tail) at the start of the slice.
- A 3D texture in an S mode uses thick blocks (for example 32x32x16 four-byte elements in
  64 KiB); every block-depth of planes holds its own copy of the whole mip chain layout. In an
  X mode, and in linear, every depth plane is a slice of its own.
- The surface's pipe-bank XOR (addrlib's `pipeBankXor`, carried on GFX10 in the low byte of the
  T#'s base-address field) is XORed into address bits 8 to 11 and 14 to 15 of an X-mode surface.
  `Surface::pipe_bank_xor` takes it; it is 0 unless a captured T# of an X-mode surface has a base
  address that is not a multiple of 64 KiB.

## Where it comes from and how it is checked

The layouts are those of the emulator (KytyPS5 `src/graphics/guest_gpu/tile.cpp`). The tests
(`cargo test --release --offline tile`) hold them against two independent sources:

- Mesa's addrlib. `src/tile/addrlib_rows.rs` is generated from `gfx10SwizzlePattern.h` by
  `tools/tile_addrlib_rows.py`: for each mode the five rows "16 pipes ... @ Navi1x" (rows 20 to
  24 of the table without the `RBPLUS` suffix). The in-block equations equal those rows for every
  coordinate; a model of `Gfx10Lib::ComputeSurfaceInfo*` / `ComputeSurfaceAddrFromCoord*` written
  in the tests agrees on every element address of a set of textures; and with the header present
  (`ref/mesa/addrlib/`) every other row is scanned to establish the table above.
- addrlib's own code. `src/tile/addrlib_vectors.rs` is generated by
  `tools/tile_addrlib_vectors.py`, which builds addrlib from its source (the files in
  `ref/mesa/addrlib/`), sets it up as a GFX10 part with 16 pipes, no RB+ and the depth mip-tail
  fix, and hashes the address of every element of 3,129 textures picked for the edges: sizes at,
  under and over a block and the mip tail limit, single rows and columns, one level, two, a full
  chain and more, layers, volumes around a block depth, block-compressed textures down to one
  texel, and pipe-bank XOR values. The same tool run as another part (`tools/tile_addrlib_vectors.cpp`
  takes the chip revision, pipe count, family and packer count) shows which modes that part
  shares with the PS5: as Raphael (family 0x95) with 2, 4, 8 or 16 pipes, linear, 256B_S, 4KB_S
  and 64KB_S give the same addresses for every one of these textures, 64KB_S_T does so only
  with 16 pipes, and 64KB_Z_X and 64KB_R_X in no configuration (a few textures small enough
  not to reach the differing address bits excepted).
- The emulator's own code. `src/tile/kyty_vectors.rs` is generated by
  `tools/tile_kyty_vectors.py`, which builds `tile.cpp` on its own and hashes the address of
  every element of 537 textures, up to 3840x2160.

The emulator and addrlib agree everywhere: on every element address of the textures above, and
on which descriptions have no layout (a depth surface with 16-byte elements or a block-compressed
format: addrlib's pattern table has a row for the former, equal to the render-target row, but its
surface computation refuses both). The one difference is the pipe-bank XOR, which the emulator
does not have.
