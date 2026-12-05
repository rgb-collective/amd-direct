// Hardware probe: where do the accesses to shader-local memory that add the thread's place go?
// 64 threads a workgroup (one wave64 wave) over 1024 words of LDS. Every thread fills words
// t + 64 * r with 0xffffffff, sets M0 from s2, writes 0x1000 + t with ds_write_addtid_b32 at
// offset 0x20, reads the same place back with ds_read_addtid_b32, and stores the 1024 words at
// output[0..1024] and the value read back at output[1024 + t].
// User SGPRs: s[0:1] = output address, s2 = M0.
.text
.p2align 8
.globl lds_addtid_probe
lds_addtid_probe:
    v_and_b32_e32 v1, 63, v0
    v_lshlrev_b32_e32 v2, 2, v1
    v_mov_b32_e32 v3, -1
    s_mov_b32 s6, 0
fill:
    ds_write_b32 v2, v3
    v_add_nc_u32_e32 v2, 0x100, v2
    s_add_u32 s6, s6, 1
    s_cmp_lt_u32 s6, 16
    s_cbranch_scc1 fill
    s_waitcnt lgkmcnt(0)
    v_add_nc_u32_e32 v4, 0x1000, v1
    s_mov_b32 m0, s2
    ds_write_addtid_b32 v4 offset:0x20
    s_waitcnt lgkmcnt(0)
    ds_read_addtid_b32 v5 offset:0x20
    s_waitcnt lgkmcnt(0)
    v_add_nc_u32_e32 v6, 0x400, v1
    v_lshlrev_b32_e32 v6, 2, v6
    global_store_dword v6, v5, s[0:1]
    v_lshlrev_b32_e32 v2, 2, v1
    v_mov_b32_e32 v6, v2
    s_mov_b32 s6, 0
copy:
    ds_read_b32 v7, v2
    s_waitcnt lgkmcnt(0)
    global_store_dword v6, v7, s[0:1]
    v_add_nc_u32_e32 v2, 0x100, v2
    v_add_nc_u32_e32 v6, 0x100, v6
    s_add_u32 s6, s6, 1
    s_cmp_lt_u32 s6, 16
    s_cbranch_scc1 copy
    s_endpgm
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
    s_code_end
