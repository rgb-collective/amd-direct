// Hardware probe: lds_memory_probe.s with its 128-bit accesses done as pairs of 64-bit ones.
// 64 threads a workgroup (one wave64 wave), 128 records of 16 bytes in LDS. In every round each
// thread writes records 2t and 2t+1 with a pattern made from the record number and the workgroup,
// then reads two records a fixed distance away and compares them with their pattern. The bits
// that ever differed go, one dword for each of the eight dwords read, to
// output[(workgroup * 64 + thread) * 8 ..].
// User SGPRs: s[0:1] = output address, s2 = rounds, s3 = distance in records (even). s4 = workgroup ID.
.text
.p2align 8
.globl lds_memory_probe_b64
lds_memory_probe_b64:
    v_mov_b32_e32 v30, s4
    v_lshlrev_b32_e32 v31, 8, v30
    v_lshlrev_b32_e32 v6, 1, v0
    v_mov_b32_e32 v20, 0
    v_mov_b32_e32 v21, 0
    v_mov_b32_e32 v22, 0
    v_mov_b32_e32 v23, 0
    v_mov_b32_e32 v24, 0
    v_mov_b32_e32 v25, 0
    v_mov_b32_e32 v26, 0
    v_mov_b32_e32 v27, 0
    s_mov_b32 s5, 0
round:
    // Own records.
    v_add_nc_u32_e32 v1, v31, v6
    v_not_b32_e32 v2, v1
    v_lshlrev_b32_e32 v3, 16, v1
    v_xor_b32_e32 v4, 0xaaaaaaaa, v1
    v_lshlrev_b32_e32 v7, 4, v6
    ds_write2_b64 v7, v[1:2], v[3:4] offset1:1
    v_add_nc_u32_e32 v8, 1, v6
    v_add_nc_u32_e32 v1, v31, v8
    v_not_b32_e32 v2, v1
    v_lshlrev_b32_e32 v3, 16, v1
    v_xor_b32_e32 v4, 0xaaaaaaaa, v1
    v_lshlrev_b32_e32 v7, 4, v8
    ds_write2_b64 v7, v[1:2], v[3:4] offset1:1
    // The records a distance away.
    v_add_nc_u32_e32 v9, s3, v6
    v_and_b32_e32 v9, 126, v9
    v_add_nc_u32_e32 v1, v31, v9
    v_not_b32_e32 v2, v1
    v_lshlrev_b32_e32 v3, 16, v1
    v_xor_b32_e32 v4, 0xaaaaaaaa, v1
    v_lshlrev_b32_e32 v7, 4, v9
    ds_read2_b64 v[10:13], v7 offset1:1
    s_waitcnt lgkmcnt(0)
    v_xor_b32_e32 v10, v10, v1
    v_xor_b32_e32 v11, v11, v2
    v_xor_b32_e32 v12, v12, v3
    v_xor_b32_e32 v13, v13, v4
    v_or_b32_e32 v20, v20, v10
    v_or_b32_e32 v21, v21, v11
    v_or_b32_e32 v22, v22, v12
    v_or_b32_e32 v23, v23, v13
    v_add_nc_u32_e32 v9, 1, v9
    v_add_nc_u32_e32 v1, v31, v9
    v_not_b32_e32 v2, v1
    v_lshlrev_b32_e32 v3, 16, v1
    v_xor_b32_e32 v4, 0xaaaaaaaa, v1
    v_lshlrev_b32_e32 v7, 4, v9
    ds_read2_b64 v[10:13], v7 offset1:1
    s_waitcnt lgkmcnt(0)
    v_xor_b32_e32 v10, v10, v1
    v_xor_b32_e32 v11, v11, v2
    v_xor_b32_e32 v12, v12, v3
    v_xor_b32_e32 v13, v13, v4
    v_or_b32_e32 v24, v24, v10
    v_or_b32_e32 v25, v25, v11
    v_or_b32_e32 v26, v26, v12
    v_or_b32_e32 v27, v27, v13
    s_add_u32 s5, s5, 1
    s_cmp_lt_u32 s5, s2
    s_cbranch_scc1 round
    v_lshl_add_u32 v14, v30, 6, v0
    v_lshlrev_b32_e32 v14, 5, v14
    global_store_dword v14, v20, s[0:1]
    global_store_dword v14, v21, s[0:1] offset:4
    global_store_dword v14, v22, s[0:1] offset:8
    global_store_dword v14, v23, s[0:1] offset:12
    global_store_dword v14, v24, s[0:1] offset:16
    global_store_dword v14, v25, s[0:1] offset:20
    global_store_dword v14, v26, s[0:1] offset:24
    global_store_dword v14, v27, s[0:1] offset:28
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
