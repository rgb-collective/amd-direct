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
