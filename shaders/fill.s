// Milestone 1 shader, wave64.
// User SGPRs: s[0:1] = output buffer address. s2 = workgroup id X (TGID_X_EN).
// v0 = thread id within the workgroup. Workgroup size is 64.
// Writes out[i] = i * 3 + 7 for global id i.
    s_lshl_b32       s3, s2, 6
    v_add_nc_u32     v1, s3, v0
    v_lshlrev_b32    v2, 2, v1
    v_mad_u32_u24    v3, v1, 3, 7
    global_store_dword v2, v3, s[0:1]
    s_waitcnt_vscnt  null, 0x0
    s_endpgm
