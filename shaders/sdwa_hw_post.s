// SDWA differential test, part 3 of 3: stores what the lowered sequence left behind at output
// dwords 16-26, then a literal the host replaces with a per-program number (dword 27), which
// proves that the outputs come from the program just written and not from stale code.
    s_mov_b64        s[24:25], exec
    s_mov_b64        exec, s[16:17]
    global_store_dword v7, v1, s[0:1] offset:64
    global_store_dword v7, v2, s[0:1] offset:68
    global_store_dword v7, v3, s[0:1] offset:72
    v_mov_b32        v15, s24
    global_store_dword v7, v15, s[0:1] offset:76
    v_mov_b32        v15, s25
    global_store_dword v7, v15, s[0:1] offset:80
    v_mov_b32        v15, vcc_lo
    global_store_dword v7, v15, s[0:1] offset:84
    v_mov_b32        v15, vcc_hi
    global_store_dword v7, v15, s[0:1] offset:88
    v_mov_b32        v15, s20
    global_store_dword v7, v15, s[0:1] offset:92
    v_mov_b32        v15, s21
    global_store_dword v7, v15, s[0:1] offset:96
    v_mov_b32        v15, s22
    global_store_dword v7, v15, s[0:1] offset:100
    v_mov_b32        v15, s23
    global_store_dword v7, v15, s[0:1] offset:104
    v_mov_b32        v15, 0x4e4f4e43
    global_store_dword v7, v15, s[0:1] offset:108
    s_waitcnt_vscnt  null, 0x0
    s_endpgm
