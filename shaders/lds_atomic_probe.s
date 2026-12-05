// Hardware probe: do atomic adds to shader-local memory all arrive?
// 1024 threads a workgroup (sixteen wave64 waves) over 1024 words of LDS. Every thread clears
// word t, then in each round adds 1 to word ((t >> shift) + round * step) % 1024, and at the end
// stores word t at output[workgroup * 1024 + thread].
// User SGPRs: s[0:1] = output address, s2 = rounds, s3 = step, s4 = shift. s5 = workgroup ID.
.text
.p2align 8
.globl lds_atomic_probe
lds_atomic_probe:
    v_and_b32_e32 v1, 0x3ff, v0
    v_lshlrev_b32_e32 v2, 2, v1
    v_mov_b32_e32 v3, 0
    ds_write_b32 v2, v3
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_mov_b32_e32 v4, 1
    v_lshrrev_b32_e32 v5, s4, v0
    s_mov_b32 s6, 0
    s_mov_b32 s7, 0
round:
    v_add_nc_u32_e32 v6, s7, v5
    v_and_b32_e32 v6, 0x3ff, v6
    v_lshlrev_b32_e32 v6, 2, v6
    ds_add_u32 v6, v4
    s_add_u32 s7, s7, s3
    s_add_u32 s6, s6, 1
    s_cmp_lt_u32 s6, s2
    s_cbranch_scc1 round
    s_waitcnt lgkmcnt(0)
    s_barrier
    ds_read_b32 v7, v2
    s_waitcnt lgkmcnt(0)
    v_mov_b32_e32 v8, s5
    v_lshlrev_b32_e32 v8, 10, v8
    v_add_nc_u32_e32 v8, v8, v0
    v_lshlrev_b32_e32 v8, 2, v8
    global_store_dword v8, v7, s[0:1]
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
