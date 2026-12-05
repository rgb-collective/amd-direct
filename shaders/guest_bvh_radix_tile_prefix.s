.text
.p2align 8
.globl guest_bvh_radix_tile_prefix
guest_bvh_radix_tile_prefix:
    // s6:7 scratch, s8:9 current digit counter, s11 tile count, s12 digit.
    s_and_b32 s15, s12, 1
    s_lshl_b32 s15, s15, 31
    s_or_b32 s15, s15, 0x40000000
    s_mov_b32 s20, 0
    s_lshl_b32 s21, s11, 10
    v_lshlrev_b32_e32 v1, 2, v0
    v_mov_b32_e32 v2, 0

.Lprefix:
    s_cmp_ge_u32 s20, s21
    s_cbranch_scc1 .Lcounter
    v_add_nc_u32_e32 v3, s20, v1
    global_load_dword v4, v3, s[6:7] glc dlc
    s_waitcnt vmcnt(0)
    v_add_nc_u32_e32 v2, v4, v2
    v_or_b32_e32 v4, s15, v2
    global_store_dword v3, v4, s[6:7] glc
    s_add_u32 s20, s20, 1024
    s_branch .Lprefix

.Lcounter:
    v_cmp_eq_u32_e32 vcc, 0, v0
    s_and_b64 exec, exec, vcc
    s_cbranch_execz .Ldone
    v_mov_b32_e32 v1, s11
    global_store_dword v0, v1, s[8:9] glc
.Ldone:
    s_waitcnt_vscnt null, 0
    s_endpgm
