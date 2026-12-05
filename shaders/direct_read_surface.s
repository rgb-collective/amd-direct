// Copies a 32-bit-per-element 2D surface out in row order (see Direct::read_surface), wave64.
// User SGPRs: s[0:1] = parameter block, s2 = workgroup id X, s3 = workgroup id Y.
// v0 = thread id in the workgroup (64 x 1 x 1).
// Parameter block: +0x00 T# (8 dwords, a 32_UINT view), +0x20 output address, +0x28 output pitch
// in elements.
    s_load_dwordx8   s[8:15], s[0:1], 0x00
    s_load_dwordx4   s[16:19], s[0:1], 0x20
    s_lshl_b32       s4, s2, 6
    v_add_nc_u32     v4, s4, v0
    v_mov_b32        v5, s3
    s_waitcnt        lgkmcnt(0)
    image_load       v6, v[4:5], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D
    s_mul_i32        s5, s3, s18
    v_add_nc_u32     v7, s5, v4
    v_lshlrev_b32    v7, 2, v7
    s_waitcnt        vmcnt(0)
    global_store_dword v7, v6, s[16:17]
    s_waitcnt_vscnt  null, 0x0
    s_endpgm
