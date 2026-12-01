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
