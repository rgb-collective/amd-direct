// Hardware probe: v_mov_b32 in SDWA form with neg/abs source modifiers. The PS5 compiler emits
// this (1,105 times in GTA VI's compute programs) as a sign flip / clear; LLVM refuses to decode
// it. Per thread id i this stores 8 dwords: f = float(i) - 100.5, b = i * 0x9E3779B1, then
// neg(f), abs(f), neg(b), abs(b), neg(abs(b)), 0.
// User SGPRs: s[0:1] = output buffer address, s2 = workgroup id X.
    s_lshl_b32       s3, s2, 6
    v_add_nc_u32     v1, s3, v0
    v_cvt_f32_u32    v2, v1
    v_add_f32        v2, 0xc2c90000, v2
    s_mov_b32        s4, 0x9E3779B1
    v_mul_lo_u32     v3, v1, s4
    .long 0x7E0802F9, 0x00160602   // v4 = v_mov_b32_sdwa -v2
    .long 0x7E0A02F9, 0x00260602   // v5 = v_mov_b32_sdwa |v2|
    .long 0x7E0C02F9, 0x00160603   // v6 = v_mov_b32_sdwa -v3
    .long 0x7E0E02F9, 0x00260603   // v7 = v_mov_b32_sdwa |v3|
    .long 0x7E1002F9, 0x00360603   // v8 = v_mov_b32_sdwa -|v3|
    v_lshlrev_b32    v9, 5, v1
    global_store_dword v9, v2, s[0:1]
    global_store_dword v9, v3, s[0:1] offset:4
    global_store_dword v9, v4, s[0:1] offset:8
    global_store_dword v9, v5, s[0:1] offset:12
    global_store_dword v9, v6, s[0:1] offset:16
    global_store_dword v9, v7, s[0:1] offset:20
    global_store_dword v9, v8, s[0:1] offset:24
    s_waitcnt_vscnt  null, 0x0
    s_endpgm
