// Hardware probe: which flat addresses reach shader-local memory (LDS) and scratch?
// 64 threads a workgroup (one wave64 wave), SCRATCH_EN set. Each thread stores through flat
// addresses whose high dword is one of four candidates and reads the place back with the LDS or
// scratch instruction. A read that returns the stored value shows the window that address is in.
// User SGPRs: s[0:1] = output address, s[2:3] = scratch address, s[4:7] = the four high dwords
// (two for LDS, then two for scratch). s8 = workgroup ID, s9 = scratch wave offset.
// output[(workgroup * 64 + thread) * 4 ..] = the four values read back (0 when the store missed).
.text
.p2align 8
.globl flat_aperture_probe
flat_aperture_probe:
    s_add_u32 s2, s2, s9
    s_addc_u32 s3, s3, 0
    s_setreg_b32 hwreg(HW_REG_FLAT_SCR_LO), s2
    s_setreg_b32 hwreg(HW_REG_FLAT_SCR_HI), s3
    v_lshlrev_b32_e32 v1, 2, v0
    v_mov_b32_e32 v10, 0
    v_add_nc_u32_e32 v11, 100, v0
    v_add_nc_u32_e32 v12, 1000, v0
    // LDS, first candidate: LDS[thread * 4]. A candidate of zero is left out.
    v_mov_b32_e32 v20, 0
    v_mov_b32_e32 v21, 0
    v_mov_b32_e32 v22, 0
    v_mov_b32_e32 v23, 0
    s_cmp_eq_u32 s4, 0
    s_cbranch_scc1 second
    ds_write_b32 v1, v10
    v_mov_b32_e32 v2, v1
    v_mov_b32_e32 v3, s4
    flat_store_dword v[2:3], v11
    s_nop 7
    s_nop 7
    ds_read_b32 v20, v1
second:
    // LDS, second candidate: LDS[256 + thread * 4].
    s_cmp_eq_u32 s5, 0
    s_cbranch_scc1 third
    v_add_nc_u32_e32 v4, 0x100, v1
    ds_write_b32 v4, v10
    v_mov_b32_e32 v5, s5
    flat_store_dword v[4:5], v12
    s_nop 7
    s_nop 7
    ds_read_b32 v21, v4
third:
    // Scratch, first candidate: offset 8.
    s_cmp_eq_u32 s6, 0
    s_cbranch_scc1 fourth
    v_mov_b32_e32 v6, 8
    scratch_store_dword v10, v6, off
    v_mov_b32_e32 v7, s6
    flat_store_dword v[6:7], v11
    s_nop 7
    s_nop 7
    scratch_load_dword v22, v6, off
fourth:
    // Scratch, second candidate: offset 16.
    s_cmp_eq_u32 s7, 0
    s_cbranch_scc1 done
    v_mov_b32_e32 v8, 16
    scratch_store_dword v10, v8, off
    v_mov_b32_e32 v9, s7
    flat_store_dword v[8:9], v12
    s_nop 7
    s_nop 7
    scratch_load_dword v23, v8, off
done:
    s_waitcnt vmcnt(0) lgkmcnt(0)
    v_mov_b32_e32 v13, s8
    v_lshl_add_u32 v13, v13, 6, v0
    v_lshlrev_b32_e32 v13, 4, v13
    global_store_dword v13, v20, s[0:1]
    global_store_dword v13, v21, s[0:1] offset:4
    global_store_dword v13, v22, s[0:1] offset:8
    global_store_dword v13, v23, s[0:1] offset:12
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
