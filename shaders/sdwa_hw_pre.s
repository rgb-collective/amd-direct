// SDWA differential test, part 1 of 3 (see src/sdwa_hw.rs). The test program is
//   sdwa_hw_pre | the SDWA instruction | sdwa_hw_mid | its lowering | sdwa_hw_post
// and runs both from the same register state, storing everything either may write.
// User SGPRs: s[0:1] = output buffer (128 bytes per lane), s[2:3] = per-lane inputs (16 bytes:
// a, b, c, unused), s[4:5] = per-wave scalars (32 bytes), s6 = threads per workgroup.
// s7 = workgroup id X, v0 = thread id in the workgroup. One wave per workgroup.
// Kept for the whole program: v7 = output offset, v12-v14 = a, b, c, s[8:15] = the wave's
// scalars, s[16:17] = EXEC at entry.
    s_mul_i32        s8, s7, s6
    v_add_nc_u32     v4, s8, v0
    v_lshlrev_b32    v5, 4, v4
    v_lshlrev_b32    v7, 7, v4
    global_load_dword v12, v5, s[2:3]
    global_load_dword v13, v5, s[2:3] offset:4
    global_load_dword v14, v5, s[2:3] offset:8
    s_lshl_b32       s8, s7, 5
    s_add_u32        s4, s4, s8
    s_addc_u32       s5, s5, 0
    s_load_dwordx8   s[8:15], s[4:5], 0x0
    s_waitcnt        vmcnt(0) lgkmcnt(0)
    s_mov_b64        s[16:17], exec
// Register state for the instruction under test: v1-v3 = a, b, c; the spare VGPRs v8-v11 hold
// junk; s20-s23 and VCC from the wave's scalars; EXEC masked by s[14:15]; SCC = bit 0 of s11.
    v_mov_b32        v1, v12
    v_mov_b32        v2, v13
    v_mov_b32        v3, v14
    v_not_b32        v8, v12
    v_not_b32        v9, v13
    v_not_b32        v10, v14
    v_mov_b32        v11, 0xdeadbeef
    s_mov_b32        s20, s8
    s_mov_b32        s21, s9
    s_mov_b32        s22, s10
    s_mov_b32        s23, s11
    s_mov_b64        vcc, s[12:13]
    s_and_b64        exec, s[16:17], s[14:15]
    s_bitcmp1_b32    s11, 0
