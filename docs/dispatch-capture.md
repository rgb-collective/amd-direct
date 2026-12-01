# Dispatch capture: format and contract

Goal: record real GTA VI compute dispatches from the KytyPS5 emulator so `amd-direct` can replay
them natively on an AMD GPU (the PS5's own machine code, re-encoded) and compare the result with
what Kyty's Vulkan path produced.

The native replay executes the original code, so it reads guest memory itself: descriptor tables
through `s_load_*` from pointers in the user-data registers, then data through the V# buffer
descriptors found there. `amd-direct` knows statically, per program, which tables and descriptors
a program reads (`amd-direct isa-access`). It exports that as a *plan file*; the hook in Kyty
captures only programs that have a plan, and dumps exactly the memory the plan names. The hook
therefore needs nothing from Kyty's own resource resolution.

First version scope: programs whose tables and descriptors are all at constant places, that use
only buffers (no images, no samplers), and no `global_*`/`flat_*`/`scratch_*`/ray instructions.

## Plan file (written by `amd-direct isa-access-export`, read by the hook)

Text, one program per block, `#` starts a comment, numbers are decimal or `0x` hex:

```
P 5e68c136049fb8d7          # program hash, 16 hex digits (the XXH3 hash Kyty and amd-direct share)
T 0 U 2 0xf0 0x280          # table 0: its address is the 64-bit pointer in user-data words 2 and 3;
                            #   the program reads bytes [0xf0, 0x280) of it
T 1 T 0 0x10 0x0 0x40       # table 1: its address is the 64-bit pointer stored at table 0 + 0x10;
                            #   the program reads bytes [0x0, 0x40) of it
V 0 T 0 0x150 r             # buffer 0: its V# (4 dwords) is at table 0 + 0x150; the program reads it
V 1 T 0 0x270 rw            # buffer 1: V# at table 0 + 0x270; read and written
V 2 U 4 w                   # buffer 2: V# is user-data words 4..7; written only
E
```

Programs that pick a descriptor out of a descriptor-table buffer by a scalar index (the game's
skinning programs do: two buffers each) need two more line kinds:

```
I 0 T 1 0x40                # index 0: the dword at table 1 + 0x40
I 1 B 0 0x120 U 7 0x150     # index 1: the dword at buffer 0's base + user_data[7] * 0x150 + 0x120
V 5 I 0 3 r                 # buffer 5: its V# is the 16 bytes at buffer 3's base + (index 0 << 4); read
```

An index is evaluated after the buffers it refers to are resolved; a `V ... I` line may only refer
to buffers and indices listed before it. A read that fails (unmapped, outside the buffer's range)
makes the dependent buffer `unmapped`.

Tables are listed before anything that refers to them. A V# is the GFX10 buffer descriptor:
word0 = base address low 32 bits, word1 bits 15:0 = base address bits 47:32, word1 bits 29:16 =
stride, word2 = number of records. The buffer's byte range is `[base, base + size)` with
`size = stride == 0 ? num_records : stride * num_records`.

## What the hook records

Per captured dispatch, two files in the capture directory, named `<seq>_<hash>` with `seq` a
6-digit running number: a text manifest `.txt` and a blob `.bin`.

Manifest lines (`key value...`; hex values carry `0x`):

```
kdcap 1
seq 12
frame 3456
hash 5e68c136049fb8d7
code_addr 0x...
kind direct                     # or indirect
initiator 0x...                 # the dispatch initiator word of the packet
dims 55 1 1                     # the three counts as the packet gave them (indirect: as read from memory)
indirect_addr 0x...             # indirect only
num_thread 64 1 1               # COMPUTE_NUM_THREAD_X/Y/Z
wave_size 64
user_sgprs 8
user_data 0x.. (16 words)
tgid_en 1 0 0
tg_size_en 0
tidig_comp_cnt 1
lds_size_dwords 0
scratch_en 0
float_mode 0xc0
vgprs 12
shared_vgprs 0
range before table 0 0x... 4096 ok 0        # phase kind id address size status blob-offset
range before buffer 1 0x... 118800 ok 4096
range after buffer 1 0x... 118800 ok 122896
end
```

- `before` ranges are read after the dispatch's inputs are final and before the dispatch can run:
  every table (whole 4 KiB pages covering its window plus 64 bytes), every buffer (read or
  written: the bytes a written buffer held before are needed too), and for indirect dispatches the
  12 bytes of arguments (`kind args`).
- `after` ranges are the written buffers, read once Kyty's dispatch has executed on the GPU and its
  result is current.
- `status`: `ok` (bytes are in the blob at the given offset), `unmapped` (guest range not mapped),
  `truncated` (larger than the per-range limit; no bytes). A dispatch with any non-`ok` range is
  still written, so the replayer can report why it was skipped.
- `end` is the last line; a manifest without it is incomplete.

Limits, from the environment (the hook does nothing at all unless the first is set):

- `KYTY_DISPATCH_CAPTURE=<dir>`: enable, write there.
- `KYTY_DISPATCH_CAPTURE_PLANS=<file>`: plan file (default `<dir>/plans.txt`).
- `KYTY_DISPATCH_CAPTURE_MAX` (default 200 dispatches), `KYTY_DISPATCH_CAPTURE_PER_HASH`
  (default 3), `KYTY_DISPATCH_CAPTURE_BYTES` (default 512 MiB in total),
  `KYTY_DISPATCH_CAPTURE_RANGE` (default 16 MiB per range), `KYTY_DISPATCH_CAPTURE_FROM_FRAME`
  (default 0: skip dispatches before this frame), `KYTY_DISPATCH_CAPTURE_AFTER_SECS` (default 0:
  skip dispatches in the first so many seconds after the emulator started; gameplay begins
  roughly 110-160 s after launch).

## The hook as implemented (emulator commits dd1118f5 and 185383cc)

### Index arithmetic and ids
The arithmetic is that of the programs' code. `user_data[w] * mul` is a 32-bit product (`s_mul_i32`); the constant is added to it without wrapping (it is the load's immediate offset). `index << 4` is a 32-bit shift (`s_lshl_b32`). `mul` and the constant of an `I .. B` line are at most 0xffffffff; the offset of an `I .. T` line is at most 1 MiB, like every table offset. An `I .. B` line may only name a buffer listed before it, an `I .. T` line a table listed before it.

Ids are below 2^32 and are defined once per kind in a program: tables, buffers and indices each have their own id space (`I 0` and `V 0` are different things). A line that repeats an id, or refers to one not yet defined, rejects the whole program.

The hook reads an index and an index-selected V# from its stored copy of the holding buffer, so that buffer must itself be capturable. If it is unmapped or larger than the range limit, or the 4 or 16 bytes do not lie inside its `[base, base + size)`, the selected buffer is written as `range before buffer <id> 0x0 0 unmapped`, without a `vsharp` line, and an index that could not be read has no `index` line. The hook does not model what the hardware returns for an out-of-range `s_buffer_load`; such a dispatch is incomplete. An entry that is all zero is a null V#: `vsharp <id> 0x0 0x0 0x0 0x0` and `range before buffer <id> 0x0 0 ok` with no bytes.

### Lines the hook writes besides the ones above
```
dx10_clamp 1
ieee_mode 0
async_compute 0
module 13924678582697190711
time_ms 200902
passed_over 14                  # dispatches of this program the per-frame limit left out since its previous capture
kyty_buffer <n> <4 V# dwords> <bound address> <bound size> <r|w|rw|-> <formatted 0|1>   # the renderer's own buffers, not plan ids
table 1 0x104b65f260            # a table's address as resolved from the plan
vsharp 3 0x46f9fb0 0x100010 0x30000 0x5204      # a buffer's V# as read at the plan's place
index 0 53847                   # an index as read (decimal)
kyty_image <id>                 # a GPU-written image starts at this buffer's address
kyty_wrote 1 1                  # whether the renderer bound this written buffer for writing
stall_us 39680 24751            # GPU-thread time of the before and after steps
```

`table`, `vsharp` and `index` lines are in evaluation order: static tables and buffers in file order, each index before the first buffer listed after it. These note lines do not raise `kdcap`; a reader must ignore keys it does not know.

### Order of range lines
Range lines are not in id order. A buffer that an index or an index-selected V# is read from is stored at that read, so its `range before` line comes before those of buffers listed ahead of it (in a stream-skinning manifest, buffer 3 precedes buffers 0, 1 and 2). The remaining `before` lines and all `after` lines follow the plan file's order. An index-selected buffer that is written gets an `after` range like any other.

### Limits as implemented
- `KYTY_DISPATCH_CAPTURE_PER_FRAME` (default 1): captures of one program in one frame. Dispatches beyond it are counted in the next capture's `passed_over` and do not count toward dropping the program. 0 captures nothing.

`KYTY_DISPATCH_CAPTURE_PER_HASH` counts captures in which every range is `ok`. A capture with a range that is not `ok` is written once per program; its further dispatches are dropped before their buffers are copied (a holding buffer can still be copied when the range that is not `ok` is only found after the index was read), and after 32 dropped dispatches the program is closed. A dispatch whose buffers do not fit the byte budget is not captured and its program is closed; the budget is checked before a holding buffer is copied, against the buffers resolved up to then, and again once all are known.

### Skinning programs: sizes seen in gameplay
Stream skinning (10 plans, 8 seen): each dispatch appends to one of two byte-addressed streams, 52,428,800 bytes at 0xfb38650000 and 26,214,400 bytes at 0xfb3b850000 (58 of 61 dispatches wrote the first, 3 the second). It reads a 42,991,392-byte buffer of 48-byte records and the 3,145,728-byte buffer of descriptors that the indices select from. With both streams stored before and after, a capture is about 200 MB. The default 16 MiB range limit truncates the streams; `KYTY_DISPATCH_CAPTURE_RANGE=67108864` is enough.

Strand skinning (5 plans): the written buffer at T0+0x2a0 is 94,371,840 bytes, and 4868af64ca36b676 and e65cf0ca070b789e also read a 182,452,224-byte buffer at T0+0x160. Use `KYTY_DISPATCH_CAPTURE_RANGE=201326592`; a capture is 235 to 238 MB, or 418 to 420 MB for those two.

Of the 12,250 MiB of skin1 blobs, the after ranges are 4,575 MiB of which 1,256,797 bytes in 405 4-KiB pages differ from the before bytes; 71% of all stored pages are zero; the run holds 35,589 distinct non-zero pages (139 MiB). A later manifest version can therefore store an after range as the changed pages of its before range, leave out zero pages, and keep pages once per run by content, without changing what the replayer reconstructs.

## Images and samplers (proposed extension)

Second scope: programs that also use images, still with every table and descriptor at a constant
place and no memory addressed from vector registers. `tools/access_export_images.py` writes their
plans to `out/capture_plans_images.txt` (`--set first`: the programs that write only 2D images from
a 2D thread grid; `writers`: every image writer; `images`: every image user; `--only <file>` keeps
a list of hashes, such as `tools/image_capture_first.txt`). `tools/image_census.py` lists and
classifies the image writers. The buffer-only file stays as it is; `--set buffers` reproduces it
byte for byte.

### Plan lines

```
X 1 T 2 0x40 w 2D lz        # image 1: its T# (8 dwords) is at table 2 + 0x40; written
X 0 T 2 0x0 r 2D lz         # image 0: T# at table 2 + 0x0; read
X 3 U 8 w 2Da lz            # image 3: T# is user-data words 8..15
S 8 B 5 0x420               # sampler 8: its S# (4 dwords) is at byte 0x420 of buffer 5 (a V line)
S 9 T 0 0x60                # sampler 9: S# at table 0 + 0x60
S 10 U 4                    # sampler 10: S# is user-data words 4..7
```

- The image line is `X` because `T` is the table line and `I` the index line of scalar-indexed
  descriptors, which starts with the same four words (`I <id> T <table> <offset>`).
- Ids are the descriptor numbers of the access plan; V, X and S lines share one id space. X and S
  lines follow the V lines, and an `S .. B` line follows the V line of its buffer.
- Access is `r`, `w`, `rw` or `q`. `q`: the program only asks for the image's size
  (`image_get_resinfo`), so the T# is needed and the texels are not.
- `<dim>` is the `dim:` of the sites that use the T# (`1D 2D 3D cube 1Da 2Da`, `mixed` if they
  differ). The instruction's `dim:` decides how many coordinates it takes; the T#'s TYPE is in the
  capture.
- `lz`: every site addresses level zero of the view (`image_load`, `image_store`, `*_lz`,
  `image_get_resinfo`). `lod`: some site names a level (`image_load_mip`, `image_store_mip`,
  `image_sample`, `image_sample_l`, ...), so any level of the view can be touched. The level a
  `lz` site reaches is still subject to the MIN_LOD fields of the T# and the S#.
- A sampler whose four words are immediates in the code has no line: the code builds it. This is
  the case for every sampling site of the `first` and `writers` sets; one program of the `images`
  set has an `S .. B` line. `tools/sampler_check.py <plan file>` checks it by executing the scalar
  code on random inputs. In the 294 programs of the `images` set the immediates are
  `{0x92 | 0 | 0x3092 | 0x1b6 | 0x180 | 0x36, 0xfff000, 0x5000000 | 0x6500000 | 0xa500000, 0}`:
  clamp to the last texel, wrap, or clamp to the border in x/y/z (word 0 bits 8:0), a depth
  comparison at 113 of the 1,582 sites (0x3000), every level allowed, and point (0x5000000),
  bilinear (0x6500000) or trilinear (0xa500000) filtering. Word 3 is always 0, so a border is
  transparent black and no site reads the border colour table.
- `image_sample` and `image_gather4` without `_lz` or `_l` have no level operand: the hardware
  derives the level of detail from the coordinates in neighbouring lanes. The emulator samples
  level zero at such a site in a compute program, so the two results can differ wherever the view
  has more than one level. Six programs of the `first` set have such sites; the block comment of
  a program says so.
- A hook that does not know `X` and `S` lines must reject the whole block (the version-1 hook does:
  an unknown line kind invalidates its program), so an image program is never captured without its
  textures. The version-1 hook also leaves out a plan that has no written `V` line; 143 of the 163
  programs of the `first` set have none, so a hook that reads `X` lines has to count a written
  image as well.

### Manifest lines

A manifest that holds any of these says `kdcap 2`. A reader must refuse a `kdcap` above the one it
knows and any `range` kind it does not know: an image range has the seven positional fields of a
buffer range, so a reader that checks neither copies the bytes to the T#'s address whatever their
layout and replays against them. `src/replay.rs` makes both checks (`KDCAP`, `RANGE_KINDS`).

```
tsharp 1 0x.. 0x.. 0x.. 0x.. 0x.. 0x.. 0x.. 0x..     # the T# as read at the plan's place
image 1 w type 9 format 71 tile 0x1b width 640 height 360 depth 1 levels 0-0/1 layers 0-0 pitch 640 compressed 0 current host kyty 2
image 2 w null                                       # the T# has no base address: no range lines
ssharp 8 0x.. 0x.. 0x.. 0x..                         # the S# as read at the plan's place
range before image 1 0x1234500000 1843200 ok 8192 linear
range after image 1 0x1234500000 1843200 ok 1851392 linear
```

- `tsharp` and `ssharp` are the raw descriptor dwords, read from guest memory by the hook itself.
  The table page (or buffer) that holds them is in the blob anyway; the lines save the reader the
  chain walk and let it check its own.
- `image <id> <access>` restates what decides the byte range and the replay route, decoded from
  the T#: TYPE (word 3 bits 31:28), FORMAT (word 1 bits 28:20), tile mode (word 3 bits 24:20),
  extent, the view's levels `first-last` out of `count` stored levels (BASE_LEVEL, LAST_LEVEL,
  MAX_MIP + 1), the view's layers (BASE_ARRAY to DEPTH), and COMPRESSION_EN (word 6 bit 21).
  `pitch` is the row length of level 0 in elements, in the layout of the image's ranges.
  `current guest|host` says which copy held the current contents when the hook read them: guest
  memory, or only the emulator's host image. `kyty <n>` is the index of the renderer's image with
  the same eight dwords, or -1 if it bound none (then its Vulkan run did not read or write it).
- `range <before|after> image <id> <address> <size> <status> <offset> <layout>`: the texel bytes
  of the whole resource, every stored level and layer, `address` being the T#'s base address
  (words 0 and 1 bits 7:0, shifted left by 8) and `size` the resource's size in the layout named.
  `before` for every image with access `r`, `w` or `rw` (a written image keeps what it held where
  the program does not store); `after` for `w` and `rw`, once the host GPU has run the dispatch.
- `<layout>` is `guest` or `linear`. `guest`: the bytes as the PS5 GPU addresses them at that
  address in the T#'s tile mode. They can be mapped in place for tile modes 0, 1, 5 and 9 without
  compression; modes 0x18, 0x1b and 0x11 need a shadow copy in another layout. `linear`: the same
  resource laid out as tile mode 0 (rows padded to the linear pitch, smallest level first), for
  images the hook can only obtain detiled; the reader maps it anywhere and points a copy of the T#
  at it with tile mode 0 and the compression bits cleared. The linear pitch is the level's width
  rounded up to 256 bytes: a 736-wide level of 4-byte texels has rows of 768, an 80-wide one rows
  of 128. A range is stored once per phase, address, size and layout; a buffer range over the
  same memory is guest bytes and is not a substitute for a `linear` image range.
- When the host image is the current copy the bytes come from the renderer's download path, not
  from guest memory, and never through a call that writes them back into guest memory or changes
  the image's dirty state.
- A T# that is all zero or has no base address is written as `image <id> <access> null` and has
  no range line: a program may list an image that only one of its branches uses
  (5d22dde2e0bee300 stores to one of two targets, chosen by a flag). It must not be a range
  status, because the hook and the reader both treat any range that is not `ok` as "this dispatch
  cannot be replayed": the hook keeps only the first such capture of a program and the reader
  skips it.
- New range status: `nodownload` (the host image is current and cannot be read back:
  multisampled, depth with compressed metadata, ...). `q` images have no range. `unmapped` and
  `truncated` are as for buffers; a 2560x1440 16-bit RGBA target is 29.5 MB, above the default
  16 MiB range limit, and twenty of them are more than the default 512 MiB for all blobs.
- A sampler with BORDER_COLOR_TYPE 3 (word 3 bits 31:30) reads the border colour table, which no
  line describes yet: such a dispatch is written with `note border_table <sampler id>` and is not
  replayable.
- Metadata surfaces (the address in T# words 6 and 7) are not captured: an image with
  COMPRESSION_EN is delivered expanded, with `compressed 1` on its `image` line telling the reader
  to clear the bit in its copy of the T#.

### Replaying images (`src/image_replay.rs`, `src/replay.rs`)

`amd-direct replay` reads manifest format 2. It refuses: a `kdcap` above 2, a range kind other
than `table`, `buffer`, `args` and `image`, an image range in a format 1 manifest, an image
range without `guest` or `linear`, any range that is not `ok` (`nodownload` included), any
`note` line (`border_table` is the only one defined; one it does not know is taken to mean the
same: something is missing), an S# with BORDER_COLOR_TYPE 3, an `image` line that contradicts
its `tsharp` line (type, format, tile mode, width, height), a `linear` range whose `pitch` is not
the linear layout's, a range shorter than its layout (every stored level and layer counted), a
written image without a `before` range, a multisampled T#, a format without a layout, two T#s
over the same memory that lay it out differently, and guest bytes of an X-mode T# whose base
field has a non-zero low byte (the pipe-bank XOR: the contract does not say whether such bytes
start at the 64 KiB boundary or at the address with the byte in it; a `linear` delivery of the
same T# is accepted, and its copy's T# gets a clean base).

Where a texture goes is decided from its T# and the layout word of its `before` range:

- guest bytes in tile mode 0, 1, 5 or 9 without COMPRESSION_EN are mapped at the T#'s base
  address with the buffers and tables, and the T# is left alone;
- guest bytes in mode 0x11, 0x18 or 0x1b, `linear` bytes, and textures with COMPRESSION_EN get a
  shadow copy: the texels are re-laid out with `tile` (a `linear` delivery is used as it is), put
  at a free 64 KiB boundary above every captured range, and each T# over that memory is replaced,
  where the plan says the program loads it (table page or user data), by the same T# with the
  copy's base address, tile mode 0, and COMPRESSION_EN and WRITE_COMPRESS_ENABLE cleared. The
  T# found at the plan's place must equal the `tsharp` line. The plan file is `plans.txt` in the
  capture directory, else `out/capture_plans_images.txt`, else `--plans=FILE`.

Several T#s can name one texture: a pass that reads one level of a mip chain and writes the
next has two with the same base address and different BASE_LEVEL. They share the texture's
ranges (stored once) and its place in the replay, each is patched where the plan locates it and
keeps its own fields, and the written image is compared, described and shown through the T# the
program stores with: its level, its format, its DST_SEL.

Shadow copies are LINEAR: the probe (`src/tex_probe.rs`) found load, sample and store bit-exact
in it for every shape and format, it is what a `linear` delivery already is, and it needs no
alignment beyond 256 bytes. `--shadow=64kb_s` uses the standard 64 KiB swizzle instead; both
give the same results on the synthetic captures.

A written image is read back from where it was placed, and both it and the emulator's `after`
range are turned into plain texels of the stored format, per level and layer, so padding never
takes part. Differences are counted per component in units of the stored format: steps of a
normalized or integer field, units in the last place of a float field, mantissa steps (at the
larger exponent) of 5_9_9_9. A 32-bit integer target of a program that packs 5_9_9_9 by hand
(the literal 0x7804000) is read as 5_9_9_9. Each image gets one of:

- `identical`;
- `nan`: bits differ and no value does (another NaN, a zero of the other sign, a 5_9_9_9 value
  with another exponent);
- `rounding`: no component is more than one unit apart (a store that rounds differently). Only
  where something can round: a difference of one unit is `differs` in an integer or
  block-compressed format, and in a program that has no floating-point instruction and no
  sampling site and reads an image of the format it writes (a copy; sRGB excepted, whose
  transfer function two GPUs need not round alike);
- `filtering`: the program has a bilinear sampler, and every difference beyond one unit is at
  most 2/256 (one filter-weight step per axis) of the spread of the sampled image around the same
  place of the picture, within two output texels' worth of input texels plus one. The line gives
  the largest difference as a fraction of that allowance;
- `differs`.

Every line that is not `identical` gives the number of differing texels and the worst and mean
difference per component, and for a texture of several levels or layers which of them differ.
`out/replay/images.tsv` has one row per written image. A written image whose `image` line says
`kyty -1` was not bound by the emulator's run; if it differs, the line says so.

What the classes let through, measured by replaying the downsample with one constant of its
code changed: one of its 39 luma coefficients off by 5% stays within the filtering tolerance
(at most 5 units, 0.12 of the allowance) and off by 0.1% within one unit; an output weight off
by 12.5%, a reference moved by one texel, scaled by 0.1% or with one 16x16 block wrong is
`differs`. A source size wrong by one texel in 1280 moves every tap by less than a filter-weight
step and changes nothing.

A copy cannot show a wrong layout that its source and target share: with the R_X equations
deliberately broken, 0afc6c834117edb6 from R_X to R_X still compares identical (both sides are
the same permutation of the same texels), while the downsample differs. That real R_X bytes
are laid out as `tile` says rests on its tests against addrlib, and on a replay that filters.

`amd-direct image-view <capture dir> [stem...] [--out=DIR]` replays the image-writing dispatches
and writes captioned PNG files to `out/view/images/` (through `tools/image_png.py`): what the
iGPU wrote, the emulator's, a difference map on a fixed scale, the image the program read, each
also at 640x360, and one sheet per image.

`amd-direct image-synth <dir>` writes 26 complete format 2 captures of 0afc6c834117edb6 (copy)
and 5d22dde2e0bee300 (13-tap downsample) on a synthetic scene, with `plans.txt`: every route
above, 8_8_8_8_UNORM, 16_16_16_16_FLOAT and 10_11_11_FLOAT sources, float and packed 5_9_9_9
targets, a null and a bound-but-unused target, and three downsamples from level 0 of a texture
into its level 1 (a shadow copy of four levels, a whole chain of eleven in place in 64KB_S, and
three levels delivered linear). Their `after` bytes come from a CPU model that
executes LLVM's text of the program. What they showed about the iGPU:

- the copy is bit-exact in every layout and route;
- its `image_store` to a half-float format rounds toward zero: against a model that rounds to
  nearest about 80% of the texels are one unit off, against one that rounds toward zero 1%;
- with taps between texel corners (a 1024x576 source) the result is up to 33 units from a model
  with exact filter weights and within one unit of a model with weights in steps of 1/256.
