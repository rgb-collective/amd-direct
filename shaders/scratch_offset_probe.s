// Hardware probe: which scratch offset does each wave get?
// 64 threads a workgroup (one wave64 wave), SCRATCH_EN set. Every thread stores the wave's scratch
// offset at output[workgroup * 64 + thread], after a pause that keeps several waves alive at once.
// User SGPRs: s[0:1] = output address. s2 = workgroup ID, s3 = scratch wave offset.
.text
.p2align 8
.globl scratch_offset_probe
scratch_offset_probe:
    s_mov_b32 s4, 0
pause:
    s_add_u32 s4, s4, 1
    s_cmp_lt_u32 s4, 0x4000
    s_cbranch_scc1 pause
    v_mov_b32_e32 v1, s3
    v_mov_b32_e32 v2, s2
    v_lshl_add_u32 v2, v2, 6, v0
    v_lshlrev_b32_e32 v2, 2, v2
    global_store_dword v2, v1, s[0:1]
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
