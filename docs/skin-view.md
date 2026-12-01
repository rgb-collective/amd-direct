# skin-view: the natively skinned characters as a point cloud

`amd-direct skin-view <capture dir>` decodes what the game's character skinning programs wrote
when a dispatch capture (docs/dispatch-capture.md) was replayed natively, and draws it. It uses no
GPU: it reads the capture, `out/replay/<stem>.native.bin` and `out/replay/summary.tsv`, so the
capture has to be replayed first (`amd-direct replay <capture dir> --while-playing`), and the last
replay run has to be the one of this capture.

```
cd /home/tremor/amd-direct
./target/release/amd-direct skin-view out/capture/skin1                # pictures
./target/release/amd-direct skin-view out/capture/skin1 --window       # plays them in a window
```

- Without `--window` it writes to `out/view/skin/`: `frame_<game frame>.png` (one per captured
  game frame), `all_frames.png`, `skin.gif` (the frames in turn with the camera turning, then the
  overview), `parts.tsv` (one line per decoded dispatch) and `extents.tsv` (see below). The
  pictures are written as PPM and converted by `tools/skin_view_png.py` (PIL).
- `--window` opens a 1280x720 SDL2 software-surface window that plays the frames in a loop, the
  camera turning: Esc, Q or closing the window quits, Space holds the frame, Left and Right step,
  C switches the emulator's parts off and on. `--seconds N` sets the time limit (default 600).
- `--no-context` leaves the emulator's parts out of pictures and window.

## What the programs write

Eight programs are decoded (`PROGRAMS` in src/skinview.rs): 1e78cde03ccbe58d, 2c06745267ef08e5,
330912b3cbbafa3f, 37d22444fcd4979e, 40994ded974c2796, 9ef8f844ad1b6666 (positions and a second
stream) and ed26cbe65641198b, 21b8328405933e17 (positions only). One dispatch skins one mesh
part of one character; one thread handles one vertex.

The job record is table 1 of every plan (`s_load_dwordx2 .., 0x34` is instruction 5 of each
program):

| offset | meaning |
|---|---|
| +0x00.. | vertex streams of the mesh data: `(byte offset << 8) \| stride` each; +0x00 is the rest position, +0x04 the tangent frame |
| +0x28 | bone palette base of this frame (index into the 3x4 matrix buffer) |
| +0x2c | bone palette base of the previous frame |
| +0x30 | base into the bone remap buffer |
| +0x34 | output word, see below |
| +0x38 | vertex count N |
| +0x3c | index into the 48-byte records at pass table +0x90; the same for all parts of a character in a frame |
| +0x40, +0x44 | descriptor indices of the mesh data and the bone remap buffer (the plan's `I` lines) |

Output word: bits 23:0, shifted left by 4, are the byte offset of the chunk; bits 25:24 pick the
output buffer (0: the V# at pass table +0x260, otherwise the one at +0x270; both are
byte-addressed, V# word 3 = 0x30005004); bit 29 and bit 28 pick the position format; bit 30
enables the second stream.

The chunk:

| offset | content |
|---|---|
| +0 | N, 0xdeadbeef, 0, 0 (thread 0 stores it), then four zero dwords |
| +32 + S*i | position of vertex i. Bit 29: three floats (S = 12). Else bit 28: one dword, `0x80000000 \| x \| y << 10 \| z << 20`, 10 bits each (S = 4). Else two dwords: y bits 7:0, x 24 bits, y bits 23:8, z 16 bits (S = 8). The packed forms store `v / 6 + 0.5`, so they cover -3..3. |
| +32 + S*N + (4+S)*i | with bit 30: the skinned tangent frame as one dword, then the position skinned with the previous frame's palette, in the same format |

- A vertex the game's visibility mask excludes gets all ones as its position; the programs do not
  write its record of the second stream.
- The tangent frame dword holds the normal octahedrally: 10 + 10 bits when bit 31 is set (then
  bits 29:20 are the tangent's angle), 8 + 8 bits otherwise (then two 7-bit fields are the
  tangent); bit 30 is the handedness. The programs encode both forms and keep the closer one.
- With bit 30 clear the six two-stream programs still run the second stream's stores with a
  stride of 0, so every thread writes the one record after the positions. No capture has this.
- Nothing in the chunk names the mesh: the tie is the job record (N and the offset).

Checked on out/capture/skin1 (61 replayed dispatches):

- For every dispatch the bytes its native replay changed lie inside `[offset, offset + 32 +
  N*(S + second))` of the buffer the output word picks; in 000003_1e78cde03ccbe58d, for one,
  they are that range to the byte (0x871fe0..0x8731e4, all 1,153 dwords).
- The header is N, 0xdeadbeef and six zeros in all 61.
- Seven pairs of dispatches skin the same mesh of the same character in consecutive frames (the
  later one's previous palette is the earlier one's palette). The later one's previous positions
  equal the earlier one's positions bit for bit in 2,503 of 2,542 vertices; the rest differ by
  one step of the 16-bit z.
- The differing dwords of the replay verdicts fall in the position streams (one step of a packed
  coordinate) and in the tangent frame dwords; `parts.tsv` lists them per stream.

## What places a part

Positions are in the character's own skinning space: the programs apply the palette matrices
to the rest position and nothing else. All parts of a character use the same palette base in a
frame, so they fit together as written.

The model matrix that places the character is not read by the eight programs. It is the first
sixteen floats of a 128-byte constant block (rows 0..2 the axes, row 3 the translation), bound by
a V# at table 0 + 0x40 in the jobs whose table 0 sits 0x80 below the job record. The block lies
in the same pages as the job records, so the capture usually has it. a6cefdb9a3c2fd5e, a
texture-sampling member of the family that is not captured, loads it (`s_load_dwordx4 s[84:87],
s[4:5], 0x40`, `s_buffer_load_dwordx16`) and multiplies the skinned position with it. The viewer
uses it for the map only, and a character is on the map only when such a block is in a captured
page of the frame.

## What is drawn

- Coloured: the position stream of each chunk a native dispatch wrote, one colour per program.
  A chunk counts as native when the native output differs from the capture's `before` bytes
  inside it; a dispatch whose native output differs anywhere else is not drawn. Comparing the
  whole output buffers takes a few seconds, so the differing extents are kept in
  `out/view/skin/extents.tsv` and reused while the native output files are unchanged.
- Grey (not native output): other parts of the same characters. A job record found in the
  frame's captured pages is used when the chunk it names has its header in the `after` bytes of
  the frame's last drawn capture and those bytes differ from the `before` bytes of the frame's
  first drawn capture, which makes it a chunk the emulator's own dispatches wrote in that frame.
- Characters are told apart by palette. A character keeps its letter from frame to frame while
  the previous-frame palette of its jobs is the palette of jobs in the frame before; where the
  capture does not hold that link the same person gets a new letter.
- The capture holds one dispatch per program and frame, so a character is never complete in
  native output.
