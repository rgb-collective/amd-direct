.text
.p2align 8
.globl guest_bvh_radix_stable_scatter
guest_bvh_radix_stable_scatter:
    // s0:1 records, s2:3 destination, s4:5 scanned bins, s6:7 tile prefix.
    // s10 row count, s12 digit, s14 tile ID.
    s_and_b32 s15, s12, 4
    s_and_b32 s16, s12, 3
    s_lshl_b32 s16, s16, 3
    s_lshl_b32 s17, s14, 9
    s_lshl_b32 s18, s14, 13
    s_mov_b32 s19, 0
    v_mov_b32_e32 v1, v0

.Lhalf:
    v_add_nc_u32_e32 v2, s17, v1
    v_cmp_gt_u32_e32 vcc, s10, v2
    s_mov_b64 s[26:27], vcc
    s_mov_b64 exec, vcc
    s_cbranch_execz .Lnext
    v_lshlrev_b32_e32 v2, 4, v2
    global_load_dwordx4 v[12:15], v2, s[0:1]
    s_waitcnt vmcnt(0)
    v_mov_b32_e32 v6, v12
    s_cmp_eq_u32 s15, 0
    s_cbranch_scc1 .Lkey
    v_mov_b32_e32 v6, v13

.Lkey:
    v_lshrrev_b32_e32 v6, s16, v6
    v_and_b32_e32 v6, 0xff, v6
    v_lshlrev_b32_e32 v5, 2, v6
    global_load_dword v10, v5, s[4:5]
    v_mov_b32_e32 v11, 0
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lprior_loaded
    s_lshl_b32 s21, s14, 10
    s_sub_u32 s21, s21, 1024
    v_add_nc_u32_e32 v2, s21, v5
    global_load_dword v11, v2, s[6:7] glc dlc

.Lprior_loaded:
    s_waitcnt vmcnt(0)
    v_and_b32_e32 v11, 0x1fffffff, v11
    v_mov_b32_e32 v4, 0
    s_mov_b32 s20, 0
    s_add_u32 s22, s18, s15

.Lscan:
    // The scan never reads beyond this real record and does not use LDS.
    v_cmp_lt_u32_e32 vcc, s20, v1
    s_and_b64 exec, s[26:27], vcc
    s_cbranch_execz .Lwrite
    v_mov_b32_e32 v2, s22
    global_load_dword v3, v2, s[0:1]
    s_waitcnt vmcnt(0)
    v_lshrrev_b32_e32 v3, s16, v3
    v_and_b32_e32 v3, 0xff, v3
    v_cmp_eq_u32_e32 vcc, v6, v3
    v_mov_b32_e32 v9, 1
    v_cndmask_b32_e32 v9, 0, v9, vcc
    v_add_nc_u32_e32 v4, v9, v4
    s_add_u32 s22, s22, 16
    s_add_u32 s20, s20, 1
    s_branch .Lscan

.Lwrite:
    s_mov_b64 exec, s[26:27]
    v_add3_u32 v2, v4, v10, v11
    v_cmp_gt_u32_e32 vcc, s10, v2
    s_and_b64 exec, s[26:27], vcc
    s_cbranch_execz .Lnext
    v_lshlrev_b32_e32 v2, 4, v2
    global_store_dwordx4 v2, v[12:15], s[2:3] glc

.Lnext:
    s_mov_b64 exec, -1
    s_cmp_lg_u32 s19, 0
    s_cbranch_scc1 .Ldone
    v_add_nc_u32_e32 v1, 256, v1
    s_mov_b32 s19, 1
    s_branch .Lhalf

.Ldone:
    s_waitcnt_vscnt null, 0
    s_endpgm
