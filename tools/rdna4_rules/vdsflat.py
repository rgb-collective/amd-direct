"""Expected gfx1200 text for the DS (LDS), FLAT (flat / global / scratch) and s_setreg lowerings
of src/isa/rdna4/vds.rs and vflat.rs.

DS keeps its operands; GFX11+ only renamed the instructions (read -> load, write -> store,
read2 / write2 -> 2addr, st64 -> stride64) and GFX12 the float min / max (min_num / max_num).
The exception is compare-and-store: ds_cmpst (compare with data0, store data1) became ds_cmpstore
(store data0, compare with data1), so the two data operands change places.

FLAT: load_dword / x2 / x3 / x4 are load_b32 / b64 / b96 / b128 and store_dword is store_b32,
with the same operands. A flat-segment store first moves its address from the PS5's private and
shared apertures (high dword 0x70000000, 0x80000000) to the ones the Linux driver sets up
(0x10000000, 0x20000000): hi - (((hi + 0x10000000) >>s 31) & 0x60000000), built in the two
spare VGPRs ctx.tmp and ctx.tmp + 1.

Global stores and atomics (none in the corpus; tools/gen_extra_vectors.py builds test vectors
from this module): global_store_dword / byte are global_store_b32 / b8 with the same operands.
The 32-bit atomics get their GFX12 names (the operand type as a suffix, smin / umin as
min_i32 / min_u32) and keep their operands. GFX12 has no glc: on an atomic it meant "return the
value from before the operation", which is th:TH_ATOMIC_RETURN, and every atomic gets
scope:SCOPE_DEV because GFX10 atomics always act at device scope.

s_setreg_b32 of FLAT_SCR_LO / HI lowers to nothing: the scratch base is set by the hardware."""
import re

DS = {
    "ds_add_u32": "ds_add_u32", "ds_min_u32": "ds_min_u32", "ds_max_u32": "ds_max_u32", "ds_or_b32": "ds_or_b32",
    "ds_add_rtn_u32": "ds_add_rtn_u32", "ds_sub_rtn_u32": "ds_sub_rtn_u32", "ds_bpermute_b32": "ds_bpermute_b32",
    "ds_min_f32": "ds_min_num_f32", "ds_max_f32": "ds_max_num_f32",
    "ds_read_b32": "ds_load_b32", "ds_read_b64": "ds_load_b64", "ds_read_b96": "ds_load_b96", "ds_read_b128": "ds_load_b128",
    "ds_read2_b32": "ds_load_2addr_b32", "ds_read2_b64": "ds_load_2addr_b64", "ds_read2st64_b32": "ds_load_2addr_stride64_b32",
    "ds_write_b16": "ds_store_b16", "ds_write_b32": "ds_store_b32", "ds_write_b64": "ds_store_b64",
    "ds_write_b96": "ds_store_b96", "ds_write_b128": "ds_store_b128",
    "ds_write2_b32": "ds_store_2addr_b32", "ds_write2_b64": "ds_store_2addr_b64", "ds_write2st64_b32": "ds_store_2addr_stride64_b32",
    "ds_read_u16_d16": "ds_load_u16_d16", "ds_read_u16_d16_hi": "ds_load_u16_d16_hi",
    "ds_read_addtid_b32": "ds_load_addtid_b32", "ds_write_addtid_b32": "ds_store_addtid_b32",
}
LOADS = {"dword": "b32", "dwordx2": "b64", "dwordx3": "b96", "dwordx4": "b128"}
STORES = {"dword": "b32", "byte": "b8"}
ATOMICS = {"swap": "swap_b32", "add": "add_u32", "sub": "sub_u32", "smin": "min_i32", "umin": "min_u32",
           "smax": "max_i32", "umax": "max_u32", "and": "and_b32", "or": "or_b32", "xor": "xor_b32"}
# The apertures: what the PS5 programs address, and what the amdgpu kernel driver programs.
PS5_PRIVATE, PS5_SHARED, PRIVATE, SHARED = 0x70000000, 0x80000000, 0x10000000, 0x20000000

def expect(o, ctx):
    mn, _, rest = o.partition(" ")
    if mn.startswith("ds_"):
        if " gds" in o: return None
        if mn == "ds_cmpst_rtn_b32":
            m = re.fullmatch(r"(v\d+), (v\d+), (v\d+), (v\d+)( offset:\d+)?", rest)
            dst, addr, cmp, new, off = m.groups()
            return [f"ds_cmpstore_rtn_b32 {dst}, {addr}, {new}, {cmp}{off or ''}"]
        return [f"{DS[mn]} {rest}"] if mn in DS else None
    m = re.fullmatch(r"(global|scratch)_load_(dword(?:x[234])?)", mn)
    if m:
        if re.search(r" (glc|slc|dlc|lds)\b", rest): return None
        return [f"{m.group(1)}_load_{LOADS[m.group(2)]} {rest}"]
    m = re.fullmatch(r"global_store_(dword|byte)", mn)
    if m:
        if re.search(r" (glc|slc|dlc)\b", rest): return None
        return [f"global_store_{STORES[m.group(1)]} {rest}"]
    m = re.fullmatch(r"global_atomic_(\w+)", mn)
    if m and m.group(1) in ATOMICS:
        if re.search(r" (slc|dlc)\b", rest): return None
        returns = rest.endswith(" glc")
        if returns: rest = rest[:-len(" glc")]
        return [f"global_atomic_{ATOMICS[m.group(1)]} {rest}{' th:TH_ATOMIC_RETURN' if returns else ''} scope:SCOPE_DEV"]
    if mn == "flat_store_dword":
        m = re.fullmatch(r"v\[(\d+):(\d+)\], (v\d+)", rest)
        if not m: return None
        lo, hi, data = int(m.group(1)), int(m.group(2)), m.group(3)
        assert hi == lo + 1
        t0, t1 = ctx.tmp, ctx.tmp + 1
        down = PS5_PRIVATE - PRIVATE
        assert PS5_SHARED - SHARED == down
        return [f"v_mov_b32_e32 v{t0}, v{lo}",
                f"v_add_nc_u32_e32 v{t1}, {0x80000000 - PS5_PRIVATE:#x}, v{hi}",
                f"v_ashrrev_i32_e32 v{t1}, 31, v{t1}",
                f"v_and_b32_e32 v{t1}, {down:#x}, v{t1}",
                f"v_sub_nc_u32_e32 v{t1}, v{hi}, v{t1}",
                f"flat_store_b32 v[{t0}:{t1}], {data}"]
    if mn == "s_setreg_b32" and re.match(r"hwreg\(HW_REG_FLAT_SCR_(LO|HI)\), ", rest):
        return []
    return None
