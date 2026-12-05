.text
.p2align 8
.globl guest_bvh_radix_tile_histogram
guest_bvh_radix_tile_histogram:
    // s0:1 records, s6:7 scratch, s10 row count, s12 digit, s14 tile ID.
    s_and_b32 s15, s12, 4
    s_and_b32 s16, s12, 3
    s_lshl_b32 s16, s16, 3
    s_lshl_b32 s17, s14, 9
    s_lshl_b32 s20, s14, 13
    s_add_u32 s20, s20, s15
    s_sub_u32 s18, s10, s17
    s_min_u32 s18, s18, 512
    s_sub_u32 s22, 512, s18
    s_mov_b32 s19, 0
    v_mov_b32_e32 v1, 0

.Lcount:
    s_cmp_ge_u32 s19, s18
    s_cbranch_scc1 .Lstore
    v_mov_b32_e32 v2, s20
    global_load_dword v4, v2, s[0:1]
    s_waitcnt vmcnt(0)
    v_lshrrev_b32_e32 v4, s16, v4
    v_and_b32_e32 v4, 0xff, v4
    v_cmp_eq_u32_e32 vcc, v0, v4
    v_mov_b32_e32 v5, 1
    v_cndmask_b32_e32 v3, 0, v5, vcc
    v_add_nc_u32_e32 v1, v3, v1
    s_add_u32 s20, s20, 16
    s_add_u32 s19, s19, 1
    s_branch .Lcount

.Lstore:
    // The original radix sort uses 0xff for padded Morton keys.
    v_cmp_eq_u32_e32 vcc, 0xff, v0
    v_mov_b32_e32 v5, s22
    v_cndmask_b32_e32 v3, 0, v5, vcc
    v_add_nc_u32_e32 v1, v3, v1
    s_lshl_b32 s21, s14, 10
    v_lshl_add_u32 v2, v0, 2, s21
    global_store_dword v2, v1, s[6:7] glc
    s_waitcnt_vscnt null, 0
    s_endpgm
