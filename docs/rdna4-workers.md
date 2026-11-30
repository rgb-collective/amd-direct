# RDNA 4 lowering: brief for workers

## What this is

`amd-direct` is a Rust research prototype that runs GTA VI's PS5 shader machine code natively on
AMD GPUs through the raw amdgpu kernel interface (no Vulkan). The PS5 GPU is GFX10.1-class ("gfx1013"
in LLVM). The code is decoded into `Inst` values and re-encoded per target:

- RDNA 2 (gfx1036, the Ryzen iGPU in this machine): done, verified on hardware.
- RDNA 4 (gfx1200 = RX 9060 XT, gfx1201 = RX 9070, "GFX12"): in progress. **There is no RDNA 4
  hardware here.** Every lowering is checked with LLVM's gfx1200 decoder instead.

The corpus is 1,072 distinct GTA VI compute programs, 4,731,581 instructions (`out/cs/*.bin`,
LLVM's gfx1013 text per instruction in `out/oracle2/<hash>.txt`). 84% of the instructions (the plain
arithmetic formats) already lower to RDNA 4 and check out. The rest is split into classes, one
worker each; you have one class.

## Hard rules

- Work only inside your own copy (the directory your task names, under `/home/tremor/amd-direct/.agents/`).
  Never edit `/home/tremor/amd-direct/src` etc. directly, never touch `/home/tremor/KytyPS5`.
- The machine is shared with a running game (an emulator on the NVIDIA GPU). Never touch the NVIDIA
  GPU, never start or stop the emulator, never run anything GPU-related except through this
  repository's own commands, which open only the AMD iGPU. iGPU commands need `--while-playing`.
  Keep iGPU dispatches small and bounded (the existing 2 s timeout pattern); an invalid instruction
  can hang the iGPU.
- Be gentle on the CPU: prefix heavy commands with `nice -n 19`, build with `-j4`, keep
  `ORACLE_THREADS` at 3 or less. `tools/rdna4_check.sh` already does this.
- No root, no package installs, no `git push`, no network use other than reading public reference
  source (LLVM, Mesa) if `ref/` lacks something.
- Do not weaken a check to make it pass. If something cannot be lowered correctly, leave it `Err`
  with a specific reason string and report it.
- No model names or tool names in code, comments or commit messages. Comments describe the code
  and the hardware facts it relies on, not the history of how you found them.

## Map

- `src/isa/mod.rs`: `Format`, `Ext` (SDWA/DPP extra dword), `Inst { format, op, w: [u32; 2], ext,
  literal, nsa }`, `decode`, `Inst::encode`. `w` holds the instruction's own dwords in the SOURCE
  (GFX10) layout.
- `src/isa/fields.rs`: named bitfields per GFX10 format: `inst.get("vdst")`, `inst.set("op", x)`,
  `inst.ext_get("src0_sel")`. Read this file first; it is the vocabulary.
- `src/isa/names_gfx10.rs`: `inst.name()` gives the mnemonic without `_e32/_e64/_sdwa/_dpp` suffix.
- `src/isa/regs.rs`: which VGPRs an instruction touches.
- `src/isa/rdna2.rs`: the RDNA 2 lowering (multiply-add split; `vop3(...)` builds a VOP3 `Inst`).
- `src/isa/layout.rs`: branch / PC-relative fixups (not your concern; a lowering may change length freely).
- `src/isa/rdna4/mod.rs`: the RDNA 4 dispatcher and the arithmetic lowering. Helpers you can use:
  `sgpr(n)` (m0 is 124 and null 125 on GFX10; GFX11+ swap them: every scalar-register-space field
  must go through this), `op12(format, op)` (GFX12 opcode for an ALU opcode), `alu(&Inst)`
  (re-encode a plain ALU instruction), `sopp(op, simm)`, `Cx { tmp }` (first of `SPARE_VGPRS` = 4
  scratch VGPRs: `tmp .. tmp+3`; they do not survive between PS5 instructions).
- `src/isa/rdna4/<class>.rs`: **your file**, currently a stub returning `Err`.
- `src/isa/ops_gfx12.rs`: generated opcode table (ALU formats only). Do not hand-edit.
- `src/isa/check.rs`: corpus helpers (`programs()`, `program_insts()`), censuses.
- `tools/rdna4_check.sh`: build, lower, LLVM-decode, compare. Quick (every 16th program) by
  default, `full` for everything. `tools/compare_rdna4.py` explains the comparison;
  `tools/rdna4_rules/alu.py` is an example rule module.
- `ref/llvm/*.td`: LLVM 21's AMDGPU instruction definitions (encodings per generation: look for
  `_gfx12`, `GFX12`, `VBUFFER`, `VIMAGE`, `VSAMPLE`, `VDS`, `VFLAT`, `SMEM_Real_gfx12`...).
  `ref/mesa/aco_assembler.cpp`: Mesa's assembler with separate `emit_*_gfx12` functions,
  `ref/mesa/aco_opcodes.py`: opcode numbers per generation, `ref/mesa/aco_insert_waitcnt.cpp`,
  `ref/mesa/aco_lower_to_hw_instr.cpp`. These are the authoritative references; read them rather
  than guessing.

## The two interfaces

Classes that expand into ordinary arithmetic (`sdwa`, `half16`) return `Vec<Inst>`: plain ALU
instructions in SOURCE (GFX10) numbering with `ext: Ext::None`. `mod.rs` re-encodes them for GFX12
with `alu()`. Because they are valid GFX10 instructions too, the same sequence can be executed on
the iGPU next to the original instruction and compared bit for bit. That hardware comparison is
the semantic proof for these classes; LLVM text only proves the encoding.

The memory classes and DPP return `Vec<u32>`: target (GFX12) dwords.

Return `Err("short specific reason")` for anything not lowered; the census groups by reason.

## The check loop

```
cd <your copy>
tools/rdna4_check.sh          # quick; prints the census and the comparison result
tools/rdna4_check.sh full     # everything, before you report
```

The comparison needs to know what your lowering *should* read as. Add `tools/rdna4_rules/<class>.py`
with `expect(old_text, ctx) -> list[str] | None`: given LLVM's gfx1013 text of a PS5 instruction,
return the gfx1200 texts of the instructions it lowers to (`None` if it is not your class).
`ctx.tmp` is the first spare VGPR number. Derive the expected text from the meaning of the PS5
instruction, not by copying what your encoder happens to produce: the rule is the specification
and the encoder is checked against it.

Useful one-liners:

```
# how does LLVM write/encode something for GFX12?
echo 'buffer_load_dword v1, v2, s[4:7], null idxen offset:16' | llvm-mc-21 -arch=amdgcn -mcpu=gfx1200 --show-encoding
# what do these bytes mean on GFX12 / on the PS5?
echo '0x01,0x00,0x05,0xc4,...' | llvm-mc-21 --disassemble -arch=amdgcn -mcpu=gfx1200
echo '...' | llvm-mc-21 --disassemble -arch=amdgcn -mcpu=gfx1013
# every form of a mnemonic in the corpus
grep -h '^buffer_load_dword ' out/oracle2/*.txt | sort | uniq -c | sort -rn | head -50
# samples per (format, opcode, kind): out/rdna4/samples.tsv
```

LLVM's gfx1013 decoder is in wave32 text mode (mask registers print as `vcc_lo`, `s6`); the gfx1200
decoder too. That is only text: the programs are wave64 and the encodings are the same.

## What LLVM cannot tell you

LLVM confirms that an encoding is valid and reads as intended. It does not confirm that the GFX12
instruction behaves like the GFX10 one. For every lowering, ask what could differ in behaviour
(operand order, implicit operands such as VCC/EXEC/M0, sign or zero extension, field widths and
ranges, cache-policy bits, what happens to untouched bits of a destination, wait counters) and
settle it from the references. Where it cannot be settled without RDNA 4 hardware, lower
conservatively and list it under `semantic_risks` in your report.

## Report

Finish with: what lowers now (census before/after on the full corpus, comparison result), the
files you changed or added, any change you needed in shared files (exact diff hunks), what is
still `Err` and why, and the semantic risks that need RDNA 4 hardware to close.
