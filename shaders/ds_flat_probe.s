// Hardware probe for the LDS / flat lowering questions that RDNA 2 can answer. One workgroup of
// 64 threads, wave64, LDS of at least 1024 bytes.
// User SGPRs: s[0:1] = output buffer address, s2 = 0: only read the aperture bases, 1: also run
// the LDS and flat-segment part.
// Per thread L this stores 16 dwords:
//   0,1  src_shared_base lo, hi       2,3  src_private_base lo, hi
//   4    LDS[256 + 4L] after a flat store through the shared aperture (0x2000 + L if it landed)
//   5    flat load of LDS[4L] through the shared aperture (0x1000 + L)
//   6    LDS[520 + 4L] after ds_write_addtid_b32 offset:512 with M0 = 8 (0x4000 + L if M0 is added)
//   7    ds_read_addtid_b32 offset:512 with M0 = 8 (0x4000 + L)
//   8    ds_read_u16_d16 of LDS[4L] into 0xaaaa5555 (0xaaaa1000 + L if the high half is kept)
//   9    ds_read_u16_d16_hi of LDS[4L] into 0xaaaa5555 (0x10005555 + (L << 16) if the low half is kept)
//   10   ds_read_b32 at 0x10000 + 4L, far outside the allocation, after a ds_write_b32 there
//   11   LDS[768 + 4L] after a flat store to the PS5's shared aperture (high dword 0x80000000)
//        with the address moved the way the RDNA 4 lowering moves it (0x6000 + L)
//   12,13,14  that move applied to 0x80000000, 0x70000000 and 0x12
    s_mov_b64        s[4:5], src_shared_base
    s_mov_b64        s[6:7], src_private_base
    v_lshlrev_b32    v1, 2, v0
    v_lshlrev_b32    v9, 6, v0
    v_mov_b32        v2, s4
    v_mov_b32        v3, s5
    v_mov_b32        v4, s6
    v_mov_b32        v5, s7
    global_store_dword v9, v2, s[0:1]
    global_store_dword v9, v3, s[0:1] offset:4
    global_store_dword v9, v4, s[0:1] offset:8
    global_store_dword v9, v5, s[0:1] offset:12
    s_cmp_eq_u32     s2, 0
    s_cbranch_scc1   done
    // LDS[4L] = 0x1000 + L, LDS[256 + 4L] = 0x3000 + L
    v_add_nc_u32     v6, 0x1000, v0
    v_add_nc_u32     v7, 0x3000, v0
    ds_write_b32     v1, v6
    ds_write_b32     v1, v7 offset:256
    s_waitcnt        lgkmcnt(0)
    // Flat store and load through the shared aperture, only if the base is set.
    s_cmp_eq_u32     s5, 0
    s_cbranch_scc1   no_aperture
    v_add_nc_u32     v10, 0x100, v1
    v_mov_b32        v11, s5
    v_add_nc_u32     v8, 0x2000, v0
    flat_store_dword v[10:11], v8
    s_waitcnt        lgkmcnt(0)
    s_waitcnt_vscnt  null, 0x0
    v_mov_b32        v12, v1
    v_mov_b32        v13, s5
    flat_load_dword  v14, v[12:13]
    s_waitcnt        vmcnt(0) lgkmcnt(0)
    global_store_dword v9, v14, s[0:1] offset:20
no_aperture:
    ds_read_b32      v15, v1 offset:256
    s_waitcnt        lgkmcnt(0)
    global_store_dword v9, v15, s[0:1] offset:16
    // addtid with M0 = 8
    s_movk_i32       m0, 0x8
    v_add_nc_u32     v16, 0x4000, v0
    ds_write_addtid_b32 v16 offset:512
    ds_read_b32      v17, v1 offset:520
    ds_read_addtid_b32 v18 offset:512
    s_waitcnt        lgkmcnt(0)
    global_store_dword v9, v17, s[0:1] offset:24
    global_store_dword v9, v18, s[0:1] offset:28
    // 16-bit loads into one half of a register
    v_mov_b32        v19, 0xaaaa5555
    v_mov_b32        v20, 0xaaaa5555
    ds_read_u16_d16  v19, v1
    ds_read_u16_d16_hi v20, v1
    s_waitcnt        lgkmcnt(0)
    global_store_dword v9, v19, s[0:1] offset:32
    global_store_dword v9, v20, s[0:1] offset:36
    // out of bounds
    v_add_nc_u32     v21, 0x10000, v1
    v_mov_b32        v22, 0x5a5a5a5a
    ds_write_b32     v21, v22
    ds_read_b32      v23, v21
    s_waitcnt        lgkmcnt(0)
    global_store_dword v9, v23, s[0:1] offset:40
    // The aperture move of the RDNA 4 flat_store lowering: hi - (((hi + 0x10000000) >>s 31) & 0x60000000)
    v_mov_b32        v24, 0x80000000
    v_add_nc_u32     v25, 0x300, v1
    v_mov_b32        v26, v25
    v_add_nc_u32     v27, 0x10000000, v24
    v_ashrrev_i32    v27, 31, v27
    v_and_b32        v27, 0x60000000, v27
    v_sub_nc_u32     v27, v24, v27
    v_mov_b32        v30, 0x70000000
    v_add_nc_u32     v31, 0x10000000, v30
    v_ashrrev_i32    v31, 31, v31
    v_and_b32        v31, 0x60000000, v31
    v_sub_nc_u32     v31, v30, v31
    v_mov_b32        v32, 0x12
    v_add_nc_u32     v33, 0x10000000, v32
    v_ashrrev_i32    v33, 31, v33
    v_and_b32        v33, 0x60000000, v33
    v_sub_nc_u32     v33, v32, v33
    global_store_dword v9, v27, s[0:1] offset:48
    global_store_dword v9, v31, s[0:1] offset:52
    global_store_dword v9, v33, s[0:1] offset:56
    v_add_nc_u32     v28, 0x6000, v0
    v_mov_b32        v29, 0
    ds_write_b32     v1, v29 offset:768
    s_waitcnt        lgkmcnt(0)
    // Store only on lanes whose moved address is in this driver's shared aperture.
    s_mov_b64        s[8:9], exec
    v_cmpx_eq_u32    s5, v27
    flat_store_dword v[26:27], v28
    s_mov_b64        exec, s[8:9]
    s_waitcnt        lgkmcnt(0)
    s_waitcnt_vscnt  null, 0x0
    ds_read_b32      v29, v1 offset:768
    s_waitcnt        lgkmcnt(0)
    global_store_dword v9, v29, s[0:1] offset:44
done:
    s_waitcnt_vscnt  null, 0x0
    s_endpgm
